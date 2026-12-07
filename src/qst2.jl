using JuMP
using GLPK

function evaluer_solution()
    model = Model(GLPK.Optimizer)
    
    m = 3
    n = 4
    U = 220
    M = 15
    c = [10, 7, 16, 6]
    f = [40, 45, 32, 55]
    b = [1, 0.6, 0.1]
    
    d1_values = [0.0, 0.5, 1.5, 3.0, 4.5, 5.5, 7.0, 7.5]
    d1_prob = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]
    
    d2_values = [0.0, 1.5, 2.5, 4.0, 5.5, 6.5, 8.0, 8.5]
    d2_prob = [0.0013, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]
    
    d3_values = [0.5, 1.0, 2.5, 3.5, 5.0, 6.5, 7.5, 9.0, 9.5]
    d3_prob = [0.00005, 0.00125, 0.0215, 0.2857, 0.3830, 0.2857, 0.0215, 0.00125, 0.00005]
    
    x_det = [4.0, 5.0, 3.0013, 2.9987]

    @variable(model, y[1:m,1:n] >= 0)
    @constraint(model, puissancemin, sum(x_det[j] for j in 1:n) >= M)
    @constraint(model, budget, sum(c[j]*x_det[j] for j in 1:n) <= U)
    @constraint(model, distribuee[j=1:n], sum(y[i,j] for i in 1:m) <= x_det[j])
    @constraint(model, demande[i=1:m], sum(y[i,j] for j in 1:n) == 0.0)

    @objective(model, Min, sum(f[j]*b[i]*y[i,j] for i in 1:m, j in 1:n))

    res = sum(c[j] * x_det[j] for j in 1:n)
    
    scenario_index = 0
    nb_feasibles = 0
    total_scenarios = length(d1_values) * length(d2_values) * length(d3_values)

    for d3 in 1:length(d3_values)
        for d2 in 1:length(d2_values)
            for d1 in 1:length(d1_values)
                scenario_index += 1
                d = [d1_values[d1], d2_values[d2], d3_values[d3]]
                p = d1_prob[d1] * d2_prob[d2] * d3_prob[d3]

                for i in 1:m
                    set_normalized_rhs(demande[i], d[i])
                end

                optimize!(model)

                if termination_status(model) == MOI.OPTIMAL
                    #println("Scénario $scenario_index: FEASIBLE | coût = ", objective_value(model))
                    res += p * objective_value(model)
                    nb_feasibles += 1
                else
                    #println("Scénario $scenario_index: NOT FEASIBLE")
                end
            end
        end
    end

    println("Nombre total de scénarios : ", total_scenarios)
    println("Nombre de scénarios réalisables : ", nb_feasibles)
    println("Pourcentage réalisables : ", round(nb_feasibles / total_scenarios * 100, digits=2), " %")

    return res
end

println("Valeur finale (coût espéré): ", evaluer_solution())








