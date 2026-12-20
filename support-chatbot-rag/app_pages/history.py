"""Page « Historique » : journal des requêtes et tickets d'escalade."""
import streamlit as st

from src.rag.config import CHEMIN_LOG, CHEMIN_TICKETS, lire_jsonl


def page_historique():
    st.markdown("<div class='titre'>Historique des <span>conversations</span></div>", unsafe_allow_html=True)
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)
    if not journal:
        st.info("Aucune requête enregistrée pour l'instant.")
        return
    import pandas as pd
    table = pd.DataFrame([{
        "Date": l["date"].replace("T", " "), "Session": l.get("session", ""), "Question": l["question"],
        "Confiance": l.get("confiance"), "Note": l.get("note") and round(l["note"], 2),
        "Escalade": "oui" if l.get("escalade") else "non", "Durée (s)": l.get("duree_s")}
        for l in reversed(journal)])
    st.dataframe(table, hide_index=True)
    tickets = lire_jsonl(CHEMIN_TICKETS, tolerant=True)
    st.markdown(f"### Tickets d'escalade ({len(tickets)})")
    if tickets:
        st.dataframe(pd.DataFrame(tickets[::-1]), hide_index=True)
