
import random
import time
from urllib.parse import quote

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_folium import st_folium

# ---------------------------- Configuration ----------------------------
st.set_page_config(page_title="TSP Casablanca — Algorithme génétique", page_icon="🧬", layout="wide")
CASABLANCA = (33.5731, -7.5898)
OSRM_URL = "https://router.project-osrm.org"

st.title("🧬 Optimisation du TSP — Casablanca")
st.caption("Choisissez les clients sur la carte, calculez les distances routières et comparez la génération initiale à la génération finale.")

if "clients" not in st.session_state:
    st.session_state.clients = []
if "last_click" not in st.session_state:
    st.session_state.last_click = None
if "results" not in st.session_state:
    st.session_state.results = None

# ---------------------------- Fonctions géographiques ----------------------------
def road_distance_matrix(points):
    """Matrice des distances routières OSRM en mètres (et non distances à vol d'oiseau)."""
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    url = f"{OSRM_URL}/table/v1/driving/{coords}"
    response = requests.get(
        url,
        params={"annotations": "distance"},
        timeout=60,
        headers={"User-Agent": "TSP-Casablanca-Streamlit/1.0"}
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "Ok" or payload.get("distances") is None:
        raise RuntimeError(f"OSRM n'a pas pu calculer la matrice : {payload.get('code', 'réponse invalide')}")
    matrix = np.array(payload["distances"], dtype=float)
    if np.isnan(matrix).any():
        raise RuntimeError("Au moins deux points ne sont pas reliés par le réseau routier. Déplacez les points concernés.")
    return matrix

def road_route(points):
    """Géométrie routière d'un itinéraire ordonné (coordonnées [lat, lon])."""
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    url = f"{OSRM_URL}/route/v1/driving/{coords}"
    response = requests.get(
        url,
        params={"overview": "full", "geometries": "geojson", "steps": "false"},
        timeout=60,
        headers={"User-Agent": "TSP-Casablanca-Streamlit/1.0"}
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise RuntimeError(f"Impossible de tracer la tournée : {payload.get('code', 'réponse invalide')}")
    # GeoJSON est en [longitude, latitude], Folium attend [latitude, longitude].
    return [[lat, lon] for lon, lat in payload["routes"][0]["geometry"]["coordinates"]]

# ---------------------------- Algorithme génétique ----------------------------
def route_length(order, matrix):
    cycle = order + [order[0]]
    return float(sum(matrix[cycle[i], cycle[i + 1]] for i in range(len(order))))

def order_crossover(parent_a, parent_b):
    """Order crossover (OX), adapté aux permutations."""
    size = len(parent_a)
    if size < 2:
        return parent_a[:]
    left, right = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[left:right + 1] = parent_a[left:right + 1]
    remaining = [gene for gene in parent_b if gene not in child]
    positions = list(range(right + 1, size)) + list(range(0, left))
    for pos, gene in zip(positions, remaining):
        child[pos] = gene
    return child

def mutate(individual, mutation_rate):
    if len(individual) >= 2 and random.random() < mutation_rate:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual

def genetic_algorithm(matrix, population_size, generations, crossover_rate, mutation_rate, seed):
    random.seed(seed)
    n = len(matrix)
    # Le client 0 est le dépôt fixe; le chromosome contient les autres clients.
    genes = list(range(1, n))
    population = []
    for _ in range(population_size):
        chromosome = genes[:]
        random.shuffle(chromosome)
        population.append(chromosome)

    def full_order(chromosome):
        return [0] + chromosome

    history = []
    initial_best = min(population, key=lambda p: route_length(full_order(p), matrix))
    best_ever = initial_best[:]
    best_distance = route_length(full_order(best_ever), matrix)
    history.append(best_distance)
    generation_zero = full_order(initial_best)

    for _gen in range(1, generations + 1):
        fitness = [route_length(full_order(ind), matrix) for ind in population]
        ranked = sorted(zip(fitness, population), key=lambda x: x[0])
        # Élitisme : les deux meilleurs individus sont conservés.
        new_population = [ranked[0][1][:]]
        if population_size > 1:
            new_population.append(ranked[1][1][:])

        while len(new_population) < population_size:
            # Sélection par tournoi
            def tournament():
                candidates = random.sample(population, min(3, len(population)))
                return min(candidates, key=lambda p: route_length(full_order(p), matrix))
            p1, p2 = tournament(), tournament()
            if random.random() < crossover_rate:
                child = order_crossover(p1, p2)
            else:
                child = p1[:]
            child = mutate(child, mutation_rate)
            new_population.append(child)

        population = new_population
        candidate = min(population, key=lambda p: route_length(full_order(p), matrix))
        candidate_distance = route_length(full_order(candidate), matrix)
        if candidate_distance < best_distance:
            best_ever = candidate[:]
            best_distance = candidate_distance
        history.append(best_distance)

    final_order = full_order(best_ever)
    return generation_zero, final_order, history

# ---------------------------- Barre latérale ----------------------------
with st.sidebar:
    st.header("⚙️ Paramètres")
    target_n = st.slider("Nombre de clients", min_value=5, max_value=14, value=8)
    st.caption("Le premier point placé est le dépôt (départ et arrivée).")
    population_size = st.slider("Taille de la population", 20, 300, 100, 10)
    generations = st.slider("Nombre de générations", 10, 500, 150, 10)
    crossover_rate = st.slider("Taux de crossover", 0.0, 1.0, 0.85, 0.05)
    mutation_rate = st.slider("Taux de mutation", 0.0, 1.0, 0.10, 0.01)
    seed = st.number_input("Graine aléatoire", min_value=0, max_value=999999, value=42, step=1)
    st.divider()
    if st.button("↩️ Effacer tous les clients", use_container_width=True):
        st.session_state.clients = []
        st.session_state.last_click = None
        st.session_state.results = None
        st.rerun()

# ---------------------------- Carte de sélection ----------------------------
left, right = st.columns([1.2, 1])
with left:
    st.subheader("1. Sélection des clients sur la carte")
    st.write(f"Clients placés : **{len(st.session_state.clients)} / {target_n}**")
    m = folium.Map(location=CASABLANCA, zoom_start=12, control_scale=True, tiles="OpenStreetMap")
    for i, (lat, lon) in enumerate(st.session_state.clients):
        folium.Marker(
            [lat, lon],
            tooltip=f"Client {i + 1}" + (" — Dépôt" if i == 0 else ""),
            popup=f"Client {i + 1}" + (" (dépôt)" if i == 0 else ""),
            icon=folium.Icon(color="red" if i == 0 else "blue", icon="home" if i == 0 else "user", prefix="fa")
        ).add_to(m)
    map_data = st_folium(m, height=540, width=None, key="client_map",
                         returned_objects=["last_clicked"])
    click = map_data.get("last_clicked") if map_data else None
    if click:
        signature = (round(click["lat"], 6), round(click["lng"], 6))
        if signature != st.session_state.last_click:
            st.session_state.last_click = signature
            if len(st.session_state.clients) < target_n:
                st.session_state.clients.append((signature[0], signature[1]))
                st.session_state.results = None
                st.rerun()
    st.caption("Cliquez sur la carte pour ajouter un client. Le premier point ajouté devient le dépôt.")

with right:
    st.subheader("2. Liste des clients")
    if st.session_state.clients:
        df_clients = pd.DataFrame([
            {"Client": f"C{i+1}" + (" (dépôt)" if i == 0 else ""), "Latitude": lat, "Longitude": lon}
            for i, (lat, lon) in enumerate(st.session_state.clients)
        ])
        st.dataframe(df_clients, use_container_width=True, hide_index=True)
        if st.button("Supprimer le dernier client", disabled=(len(st.session_state.clients) == 0)):
            st.session_state.clients.pop()
            st.session_state.results = None
            st.rerun()
    else:
        st.info("Aucun client pour le moment. Cliquez sur la carte pour commencer.")
    if len(st.session_state.clients) == target_n:
        st.success("Nombre de clients atteint.")
    elif len(st.session_state.clients) > target_n:
        st.warning("Réduisez le nombre de clients ou effacez la liste.")

st.divider()
ready = len(st.session_state.clients) == target_n
run = st.button("🚀 Calculer la tournée optimale", type="primary", use_container_width=True, disabled=not ready)

if run:
    try:
        with st.spinner("Calcul des distances routières réelles via OSRM / OpenStreetMap..."):
            matrix = road_distance_matrix(st.session_state.clients)
        with st.spinner("Exécution de l'algorithme génétique..."):
            gen0, final_order, history = genetic_algorithm(
                matrix, population_size, generations, crossover_rate, mutation_rate, int(seed)
            )
        with st.spinner("Récupération des tracés routiers des deux tournées..."):
            gen0_points = [st.session_state.clients[i] for i in gen0] + [st.session_state.clients[gen0[0]]]
            final_points = [st.session_state.clients[i] for i in final_order] + [st.session_state.clients[final_order[0]]]
            gen0_geometry = road_route(gen0_points)
            final_geometry = road_route(final_points)
        st.session_state.results = {
            "matrix": matrix, "gen0": gen0, "final": final_order, "history": history,
            "gen0_geometry": gen0_geometry, "final_geometry": final_geometry,
            "gen0_distance": route_length(gen0, matrix),
            "final_distance": route_length(final_order, matrix)
        }
    except requests.RequestException as e:
        st.error(f"Erreur de connexion au service de routage OSRM : {e}")
    except Exception as e:
        st.error(f"Calcul impossible : {e}")

# ---------------------------- Résultats ----------------------------
result = st.session_state.results
if result:
    st.header("3. Résultats de l'optimisation")
    improvement = (1 - result["final_distance"] / result["gen0_distance"]) * 100 if result["gen0_distance"] else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distance — génération 0", f"{result['gen0_distance']/1000:.2f} km")
    c2.metric("Distance — génération finale", f"{result['final_distance']/1000:.2f} km")
    c3.metric("Amélioration", f"{improvement:.2f} %")
    c4.metric("Générations exécutées", str(len(result["history"]) - 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(result["history"]))),
        y=[d / 1000 for d in result["history"]],
        mode="lines",
        name="Meilleure distance (historique)",
        line=dict(width=3)
    ))
    fig.update_layout(
        title="Évolution de la meilleure distance selon les générations",
        xaxis_title="Génération",
        yaxis_title="Distance routière (km)",
        hovermode="x unified",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    def order_label(order):
        return " → ".join(f"C{i+1}" for i in (order + [order[0]]))

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Meilleur chemin — Génération 0")
        st.write(order_label(result["gen0"]))
        st.metric("Distance", f"{result['gen0_distance']/1000:.2f} km")
    with col_b:
        st.subheader("Meilleur chemin — Génération finale")
        st.write(order_label(result["final"]))
        st.metric("Distance", f"{result['final_distance']/1000:.2f} km")

    st.subheader("Comparaison des tournées sur le réseau routier")
    route_map = folium.Map(location=CASABLANCA, zoom_start=12, control_scale=True, tiles="OpenStreetMap")
    for i, (lat, lon) in enumerate(st.session_state.clients):
        folium.CircleMarker(
            [lat, lon], radius=7, color="black", weight=1,
            fill=True, fill_opacity=1,
            tooltip=f"C{i+1}" + (" — dépôt" if i == 0 else "")
        ).add_to(route_map)
    folium.PolyLine(result["gen0_geometry"], color="#e67e22", weight=4, opacity=0.8,
                    tooltip="Génération 0").add_to(route_map)
    folium.PolyLine(result["final_geometry"], color="#1677ff", weight=5, opacity=0.9,
                    tooltip="Génération finale").add_to(route_map)
    folium.LayerControl().add_to(route_map)
    st_folium(route_map, height=600, width=None, key="result_map", returned_objects=[])

    st.caption("Distances issues du réseau routier OpenStreetMap via OSRM. Les distances sont celles des itinéraires les plus rapides calculés par le moteur, pas des distances géodésiques. La tournée est un cycle qui revient au dépôt.")
    export = pd.DataFrame({
        "Génération": list(range(len(result["history"]))),
        "Meilleure distance (km)": [d / 1000 for d in result["history"]]
    })
    st.download_button("Télécharger l'évolution (CSV)", export.to_csv(index=False).encode("utf-8"),
                       "evolution_tsp_casablanca.csv", "text/csv")

st.divider()
st.caption("Carte © OpenStreetMap contributors | Calcul d'itinéraires © OSRM. Le serveur public de démonstration est soumis à des limites d'usage et n'offre aucune garantie de disponibilité.")
