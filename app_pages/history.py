"""Page « Historique » : journal des requêtes et tickets d'escalade."""

# Interface Web avec Streamlit
import streamlit as st

# Lecture des fichiers de journalisation et des tickets
from src.rag.config import CHEMIN_LOG, CHEMIN_TICKETS, lire_jsonl


# ============================================================
# 1. PAGE HISTORIQUE
# ============================================================

def page_historique():

    # Affiche le titre de la page
    st.markdown(
        "<div class='titre'>Historique des <span>conversations</span></div>",
        unsafe_allow_html=True
    )

    # Récupère les anciennes requêtes depuis le fichier JSONL
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)

    # Vérifie si le journal contient des données
    if not journal:
        st.info("Aucune requête enregistrée pour l'instant.")
        return

    # Importe Pandas pour organiser les données sous forme de tableau
    import pandas as pd

    # Prépare les informations de chaque requête
    table = pd.DataFrame([{
        "Date": l["date"].replace("T", " "),
        "Session": l.get("session", ""),
        "Question": l["question"],
        "Confiance": l.get("confiance"),
        "Note": l.get("note") and round(l["note"], 2),
        "Escalade": "oui" if l.get("escalade") else "non",
        "Durée (s)": l.get("duree_s")
    } for l in reversed(journal)])

    # Affiche l'historique des conversations dans un tableau
    st.dataframe(table, hide_index=True)

    # Récupère les tickets d'escalade enregistrés
    tickets = lire_jsonl(CHEMIN_TICKETS, tolerant=True)

    # Affiche le nombre total de tickets
    st.markdown(f"### Tickets d'escalade ({len(tickets)})")

    # Affiche les tickets dans un tableau s'ils existent
    if tickets:
        st.dataframe(pd.DataFrame(tickets[::-1]), hide_index=True)

