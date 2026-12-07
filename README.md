# Optimisation sous incertitude : planification de capacités

Problème de **planification d'investissement en capacités de production** (4 technologies, 3 niveaux de demande) lorsque la demande est incertaine. Le problème est résolu successivement avec plusieurs approches, pour comparer leur coût et leur robustesse.

## Approches

| Question | Approche | Fichier |
|----------|----------|---------|
| 1 | Modèle **déterministe** (demande moyenne) | `src/qst1.jl` |
| 2 | Génération des scénarios réalisables et modèle **robuste** | `src/qst2.jl` |
| 3 | Modèle **stochastique à deux étapes** (forme extensive) | `src/qst3.jl` |
| 3 bis | **Décomposition de Benders / L-shaped** | `src/Lshaped.jl` |

Les scénarios sont construits à partir des lois discrètes des trois demandes (produit cartésien, probabilités normalisées).

## Utilisation

```julia
using Pkg; Pkg.add(["JuMP", "GLPK"])
include("src/main.jl")   # exécute toutes les questions
include("src/qst1.jl")   # ou une question seule
```

## Structure

```
src/       # modèles Julia (main.jl lance tout)
docs/      # formulation mathématique du modèle stochastique
rapport/   # rapport détaillé (modélisation, résultats, analyse)
```

## Auteurs

- Gaya Yadel
- Nello Cannavacciuolo
