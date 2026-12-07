using JuMP, GLPK

# Données du problème
n = 4  
m = 3  

c = [10, 7, 16, 6] 
f = [40, 45, 32, 55]  
beta = [1, 0.6, 0.1]  
mu = [3.0013, 4.0, 5.0]  

U = 220  
M = 15   

# Modèle d'optimisation
model = Model(GLPK.Optimizer)

# Variables de décision
@variable(model, x[1:n] >= 0)  
@variable(model, y[1:m, 1:n] >= 0)  

# Fonction objectif : minimiser le coût total
cout_de_la_demande = sum(f[j] * beta[i] * y[i, j] for i in 1:m, j in 1:n)
cout_dinvestissement = sum(c[j] * x[j] for j in 1:n)
@objective(model, Min, cout_dinvestissement + cout_de_la_demande)

# Contraintes
@constraint(model, sum(x) >= M)  
@constraint(model, sum(c[j] * x[j] for j in 1:n) <= U)  

# Contraintes de production
@constraint(model, [j in 1:n], sum(y[i, j] for i in 1:m) <= x[j])  
@constraint(model, [i in 1:m], sum(y[i, j] for j in 1:n) == mu[i])  

# Résolution du modèle
optimize!(model)

# Affichage des résultats
println("la solution d´eterministe :", value.(x))
println("Production optimale par segment :", value.(y))
println("Cout total optimal :", objective_value(model))





