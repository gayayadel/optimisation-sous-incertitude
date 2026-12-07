using JuMP, GLPK, Printf

#Données du problème 
n = 4  
m = 3  
c = [10, 7, 16, 6]    
f = [40, 45, 32, 55]  
beta = [1.0, 0.6, 0.1] 
M = 15  
U = 220 

# === Données des scénarios ===
d1_vals = [0.0, 0.5, 1.5, 3.0, 4.5, 5.5, 7.0, 7.5]
d1_probs = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

d2_vals = [0.0, 1.5, 2.5, 4.0, 5.5, 6.5, 8.0, 8.5]
d2_probs = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

d3_vals = [0.5, 1.0, 2.5, 3.5, 5.0, 6.5, 7.5, 9.0, 9.5]
d3_probs = [0.00005, 0.00125, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

# === Normalisation des probabilités ===
d1_probs = d1_probs ./ sum(d1_probs)
d2_probs = d2_probs ./ sum(d2_probs)
d3_probs = d3_probs ./ sum(d3_probs)

# === Structure pour les scénarios ===
struct Scenario
    demand::Vector{Float64}
    prob::Float64
end

# === Génération des scénarios ===
function generate_scenarios()
    scenarios = Scenario[]
    total_prob = 0.0
    
    for (i,d1) in enumerate(d1_vals), (j,d2) in enumerate(d2_vals), (k,d3) in enumerate(d3_vals)
        prob = d1_probs[i] * d2_probs[j] * d3_probs[k]
        push!(scenarios, Scenario([d1, d2, d3], prob))
        total_prob += prob
    end
    
    # Normalisation finale
    return [Scenario(s.demand, s.prob/total_prob) for s in scenarios]
end

scenarios = generate_scenarios()
println("Nombre total de scénarios : ", length(scenarios))

# === Paramètres L-Shaped ===
const MAX_ITERATIONS = 50
const TOLERANCE = 1e-4

# === Modèle maître ===
master = Model(GLPK.Optimizer)
@variable(master, x[1:n] >= 0)
@variable(master, θ >= 0)  
# Objectif maître
@objective(master, Min, sum(c[j]*x[j] for j in 1:n) + θ)

# Contraintes de base
@constraint(master, sum(x[j] for j in 1:n) >= M)
@constraint(master, sum(c[j]*x[j] for j in 1:n) <= U)

# === Fonction sous-problème ===
function solve_subproblem(x_val, scenario)
    model = Model(GLPK.Optimizer)
    set_silent(model)
    
    @variable(model, y[1:m, 1:n] >= 0)
    @objective(model, Min, sum(f[j] * beta[i] * y[i,j] for i in 1:m, j in 1:n))
    
    # Contraintes avec noms explicites
    @constraint(model, cap_constr[j in 1:n], sum(y[i,j] for i in 1:m) <= x_val[j])
    @constraint(model, dem_constr[i in 1:m], sum(y[i,j] for j in 1:n) == scenario.demand[i])
    
    optimize!(model)
    
    status = termination_status(model)
    
    if status == MOI.OPTIMAL
        return (
            optimal = true,
            cost = objective_value(model),
            dual_cap = [dual(cap_constr[j]) for j in 1:n],
            dual_demand = [dual(dem_constr[i]) for i in 1:m]
        )
    else
        return (optimal = false, cost = Inf)
    end
end

# === Algorithme L-Shaped ===
function solve_lshaped()
    println("\n=== Début de l'algorithme L-Shaped ===")
    converged = false
    iteration = 0
    prev_upper_bound = Inf
    lower_bound = -Inf
    
    while !converged && iteration < MAX_ITERATIONS
        iteration += 1
        
        # Résolution du maître
        optimize!(master)
        if termination_status(master) != MOI.OPTIMAL
            error("Problème maître non résolu à l'optimalité")
        end
        
        current_x = value.(x)
        current_θ = value(θ)
        lower_bound = objective_value(master)
        
        # Résolution des sous-problèmes
        total_cost = sum(c[j]*current_x[j] for j in 1:n)
        expected_recourse = 0.0
        cuts_added = 0
        
        for s in scenarios
            sub_result = solve_subproblem(current_x, s)
            
            if sub_result.optimal
                expected_recourse += s.prob * sub_result.cost
                
                # Ajout de coupe optimalité (Benders)
                @constraint(master, θ >= sum(sub_result.dual_cap[j] * (x[j] - current_x[j]) for j in 1:n))
                cuts_added += 1
            else
                # Gestion des scénarios infaisables
                #@warn "Scénario infaisable détecté. Solution actuelle peut être inadéquate."
                expected_recourse += 1e6  # Pénalité importante
            end
        end
        
        upper_bound = total_cost + expected_recourse
        gap = abs(upper_bound - lower_bound) / max(abs(upper_bound), 1e-10)
        
        @printf("Itération %2d | LB: %.4f | UB: %.4f | Gap: %.2f%% | Coupes ajoutées: %d\n",
                iteration, lower_bound, upper_bound, 100*gap, cuts_added)
        
        # Critère d'arrêt
        if gap < TOLERANCE
            converged = true
            println("Convergence atteinte !")
        end
        
        prev_upper_bound = upper_bound
    end
    
    # Vérification finale de la solution
    optimize!(master)
    if termination_status(master) != MOI.OPTIMAL
        error("Solution finale non optimale")
    end
    
    return (
        x = value.(x),
        θ = value(θ),
        lower_bound = objective_value(master),
        upper_bound = prev_upper_bound,
        converged = converged,
        iterations = iteration
    )
end

# === Exécution ===
results = solve_lshaped()

# === Résultats finaux ===
println("\n=== Résultats ===")
println("Solution optimale x* : ", round.(results.x, digits=4))
@printf("Coût total estimé : %.4f\n", results.lower_bound)
println("Détail des coûts:")
@printf("- Investissement : %.4f\n", sum(c[j]*results.x[j] for j in 1:n))
@printf("- Production estimée : %.4f\n", results.θ)

if !results.converged
    println("\nAttention: L'algorithme n'a pas convergé après $(results.iterations) itérations")
end










