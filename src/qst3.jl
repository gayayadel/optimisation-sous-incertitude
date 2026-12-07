using JuMP, GLPK

# Données du problème 
n = 4  
m = 3  
c = [10, 7, 16, 6]    
f = [40, 45, 32, 55]  
beta = [1.0, 0.6, 0.1] 
M = 15  
U = 220 

# === Solution déterministe de référence ===
x_det = [4.0, 5.0, 3.0013, 2.9987]

# === Données des scénarios ===
d1_vals = [0.0, 0.5, 1.5, 3.0, 4.5, 5.5, 7.0, 7.5]
d1_probs = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

d2_vals = [0.0, 1.5, 2.5, 4.0, 5.5, 6.5, 8.0, 8.5]
d2_probs = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

d3_vals = [0.5, 1.0, 2.5, 3.5, 5.0, 6.5, 7.5, 9.0, 9.5]
d3_probs = [0.00005, 0.00125, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]

# === Normalisation initiale des probabilités ===
d1_probs = d1_probs ./ sum(d1_probs)
d2_probs = d2_probs ./ sum(d2_probs)
d3_probs = d3_probs ./ sum(d3_probs)

# === Structure pour stocker les scénarios ===
struct Scenario
    demand::Vector{Float64}
    prob::Float64
end

# === Fonction pour vérifier la faisabilité ===
function is_feasible(demand, x)
    model = Model(GLPK.Optimizer)
    set_silent(model)
    
    @variable(model, y[1:m, 1:n] >= 0)
    
    # Contraintes de capacité
    for j in 1:n
        @constraint(model, sum(y[i,j] for i in 1:m) <= x[j])
    end
    
    # Contraintes de demande
    for i in 1:m
        @constraint(model, sum(y[i,j] for j in 1:n) == demand[i])
    end
    
    optimize!(model)
    return termination_status(model) == MOI.OPTIMAL
end

# === Génération et filtrage des scénarios ===
function generate_feasible_scenarios()
    feasible_scenarios = Scenario[]
    total_prob = 0.0  # Déclaré localement dans la fonction

    println("Génération des scénarios...")
    for (i,d1) in enumerate(d1_vals), (j,d2) in enumerate(d2_vals), (k,d3) in enumerate(d3_vals)
        demand = [d1, d2, d3]
        prob = d1_probs[i] * d2_probs[j] * d3_probs[k]
        
        if is_feasible(demand, x_det)
            push!(feasible_scenarios, Scenario(demand, prob))
            total_prob += prob
        end
    end

    # Normalisation finale
    for s in feasible_scenarios
        s = Scenario(s.demand, s.prob / total_prob)  # Crée une nouvelle instance
    end

    println("Scénarios réalisables retenus : ", length(feasible_scenarios))
    println("Probabilité totale normalisée : ", sum(s.prob for s in feasible_scenarios))
    return feasible_scenarios
end

feasible_scenarios = generate_feasible_scenarios()

# === Modèle stochastique ===
model = Model(GLPK.Optimizer)

# Variables
@variable(model, x[1:n] >= 0)
@variable(model, y[1:length(feasible_scenarios), 1:m, 1:n] >= 0)

# Objectif
@objective(model, Min, 
    sum(c[j] * x[j] for j in 1:n) + 
    sum(feasible_scenarios[s].prob * 
        sum(f[j] * beta[i] * y[s,i,j] for i in 1:m, j in 1:n) 
    for s in 1:length(feasible_scenarios))
)

# Contraintes
@constraint(model, sum(x[j] for j in 1:n) >= M)
@constraint(model, sum(c[j] * x[j] for j in 1:n) <= U)

for s in 1:length(feasible_scenarios)
    for j in 1:n
        @constraint(model, sum(y[s,i,j] for i in 1:m) <= x[j])
    end
    for i in 1:m
        @constraint(model, sum(y[s,i,j] for j in 1:n) == feasible_scenarios[s].demand[i])
    end
end

# === Résolution ===
optimize!(model)

# === Résultats ===
println("\n=== Résultats ===")
println("Capacités optimales (valeur de x) : ", round.(value.(x), digits=4))
println("Coût total attendu  : ", round(objective_value(model), digits=4))

#on calcule seulement sur les scénarios réalisables 
#normalisation    solution autour de 341 355

