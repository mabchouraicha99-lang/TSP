
# TSP Casablanca — Streamlit + algorithme génétique

## Fonctionnalités
- Carte OpenStreetMap interactive centrée sur Casablanca.
- Ajout des 5 à 14 clients par clic sur la carte.
- Le premier client ajouté est le dépôt (départ et arrivée).
- Distances routières réelles calculées via la matrice OSRM `Table` (mètres).
- Algorithme génétique : sélection par tournoi, crossover OX, mutation par échange et élitisme.
- Comparaison des meilleurs chemins de la génération 0 et de la dernière génération.
- Courbe d'évolution, tracés routiers et export CSV.

## Installation
Python 3.10+ recommandé.

```bash
python -m venv .venv
# Windows :
.venv\Scripts\activate
# macOS / Linux :
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Utilisation
1. Choisir le nombre de clients (5 à 14) dans la barre latérale.
2. Cliquer sur la carte pour placer chaque client. Le premier est le dépôt.
3. Régler la taille de population, le nombre de générations, le crossover et la mutation.
4. Cliquer sur « Calculer la tournée optimale ».

## Notes importantes
- Les distances ne sont pas « à vol d'oiseau » : la matrice vient du service OSRM sur le réseau routier OpenStreetMap.
- OSRM renvoie les distances des itinéraires les plus rapides selon le profil `driving`; ce n'est pas nécessairement le plus court chemin en kilomètres.
- Le serveur public `router.project-osrm.org` est un serveur de démonstration : usage raisonnable uniquement, disponibilité non garantie et limites de débit. Pour un déploiement durable, utiliser une instance OSRM personnelle ou un fournisseur de routage avec SLA.
- Les cartes OpenStreetMap doivent conserver leur attribution. Respecter également la politique d'utilisation des tuiles.
- Le problème traité est un TSP cyclique : retour au dépôt obligatoire.
