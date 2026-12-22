"""Page « Statistiques » : utilisation (journal) et résultats de l'évaluation (eval/).
Les chiffres sont réels, calculés à partir des fichiers : rien n'est inventé."""

# Interface Web avec Streamlit
import streamlit as st

# Chemins des fichiers contenant les journaux et les résultats d'évaluation
from src.rag.config import CHEMIN_LOG, CHEMIN_RESULTATS, CHEMIN_RETOURS, EVAL_DIR, lire_jsonl


# ============================================================
# 1. CALCUL DES STATISTIQUES RÉELLES
# ============================================================

def stats_reelles():
    # Récupère les requêtes enregistrées
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)

    # Calcule le nombre total de requêtes
    n = len(journal)

    # Récupère les durées de traitement disponibles
    durees = [l["duree_s"] for l in journal if l.get("duree_s") is not None]

    # Sélectionne les réponses ayant un niveau de confiance connu
    avec_note = [l for l in journal if l.get("confiance") in ("haute", "moyenne", "basse")]

    # Compte les réponses ayant une confiance haute
    hautes = sum(l["confiance"] == "haute" for l in avec_note)

    # Récupère les résultats des questions appartenant au groupe sujet
    evaluation = [
        e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True)
        if e.get("groupe") == "sujet"
    ]

    # Initialise le résultat de Hit@5
    hit = None

    # Calcule Hit@5 en comparant les documents retrouvés aux pages attendues
    if evaluation:
        hit = 100 * sum(
            bool(set(e["docs_rerank"]) & set(e["pages_attendues"]))
            for e in evaluation
        ) / len(evaluation)

    # Retourne les statistiques sous forme de dictionnaire
    return {
        "hit": "—" if hit is None else f"{hit:.0f} %",
        "haute": "—" if not avec_note else f"{100 * hautes / len(avec_note):.0f} %",
        "temps": "—" if not durees else f"{sum(durees) / len(durees):.1f} s",
        "n": n,
    }


# ============================================================
# 2. AFFICHAGE DE LA PAGE STATISTIQUES
# ============================================================

def page_stats():

    # Importe Pandas pour manipuler les données et créer des tableaux
    import pandas as pd

    # Affiche le titre de la page
    st.markdown(
        "<div class='titre'><span>Statistiques</span> et évaluation</div>",
        unsafe_allow_html=True
    )

    # Récupère le journal des requêtes
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)

    # ========================================================
    # 3. STATISTIQUES D'UTILISATION
    # ========================================================

    st.markdown("### Utilisation (journal des requêtes)")

    if journal:

        # Calcule le nombre de requêtes pour chaque niveau de confiance
        par_niveau = pd.Series([
            l.get("confiance") or "erreur" for l in journal
        ]).value_counts()

        # Crée deux colonnes pour organiser les statistiques
        a, b = st.columns(2)

        # Affiche un graphique de répartition des niveaux de confiance
        a.bar_chart(par_niveau)

        # Affiche le nombre total de requêtes
        b.metric("Requêtes", len(journal))

        # Affiche le nombre de demandes transmises à un expert
        b.metric(
            "Escalades",
            sum(bool(l.get("escalade")) for l in journal)
        )

        # Récupère les avis des utilisateurs
        retours = lire_jsonl(CHEMIN_RETOURS, tolerant=True)

        # Affiche le nombre d'avis positifs sur le total des avis
        b.metric(
            "Avis « utile »",
            f"{sum(r['avis'] == 'oui' for r in retours)} / {len(retours)}"
        )

    else:
        # Message affiché si aucune requête n'a été enregistrée
        st.info("Aucune requête enregistrée pour l'instant.")

    # ========================================================
    # 4. ÉVALUATION DU SYSTÈME RAG
    # ========================================================

    st.markdown("### Évaluation sur le jeu de questions-tests")

    # Définit les fichiers d'évaluation et leurs titres
    for fichier, titre in (
        ("tableau_recherche.csv", "Qualité de la recherche (questions du sujet)"),
        ("tableau_incertitude.csv", "Gestion de l'incertitude, par groupe")
    ):

        # Vérifie si le fichier d'évaluation existe
        if (EVAL_DIR / fichier).exists():

            # Affiche le titre du tableau
            st.markdown(f"**{titre}**")

            # Lit et affiche les résultats du fichier CSV
            st.dataframe(
                pd.read_csv(EVAL_DIR / fichier).rename(
                    columns={"Unnamed: 0": " "}
                ),
                hide_index=True
            )

    # ========================================================
    # 5. AFFICHAGE DU GRAPHIQUE COMPARATIF
    # ========================================================

    # Vérifie si le graphique comparatif existe
    if (EVAL_DIR / "comparaison_recherche.png").exists():

        # Affiche le graphique des résultats de recherche
        st.image(str(EVAL_DIR / "comparaison_recherche.png"))
