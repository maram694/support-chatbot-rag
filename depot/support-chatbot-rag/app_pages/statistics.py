"""Page « Statistiques » : utilisation (journal) et résultats de l'évaluation (eval/).
Les chiffres sont réels, calculés à partir des fichiers : rien n'est inventé."""
import streamlit as st

from src.rag.config import CHEMIN_LOG, CHEMIN_RESULTATS, CHEMIN_RETOURS, EVAL_DIR, lire_jsonl


def stats_reelles():
    """Chiffres réels, calculés à partir du journal et de l'évaluation (rien d'inventé)."""
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)
    n = len(journal)
    durees = [l["duree_s"] for l in journal if l.get("duree_s") is not None]
    avec_note = [l for l in journal if l.get("confiance") in ("haute", "moyenne", "basse")]
    hautes = sum(l["confiance"] == "haute" for l in avec_note)
    evaluation = [e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True) if e.get("groupe") == "sujet"]
    hit = None
    if evaluation:
        hit = 100 * sum(bool(set(e["docs_rerank"]) & set(e["pages_attendues"])) for e in evaluation) / len(evaluation)
    return {
        "hit": "—" if hit is None else f"{hit:.0f} %",
        "haute": "—" if not avec_note else f"{100 * hautes / len(avec_note):.0f} %",
        "temps": "—" if not durees else f"{sum(durees) / len(durees):.1f} s",
        "n": n,
    }


def page_stats():
    import pandas as pd
    st.markdown("<div class='titre'><span>Statistiques</span> et évaluation</div>", unsafe_allow_html=True)
    journal = lire_jsonl(CHEMIN_LOG, tolerant=True)
    st.markdown("### Utilisation (journal des requêtes)")
    if journal:
        par_niveau = pd.Series([l.get("confiance") or "erreur" for l in journal]).value_counts()
        a, b = st.columns(2)
        a.bar_chart(par_niveau)
        b.metric("Requêtes", len(journal))
        b.metric("Escalades", sum(bool(l.get("escalade")) for l in journal))
        retours = lire_jsonl(CHEMIN_RETOURS, tolerant=True)
        b.metric("Avis « utile »", f"{sum(r['avis'] == 'oui' for r in retours)} / {len(retours)}")
    else:
        st.info("Aucune requête enregistrée pour l'instant.")
    st.markdown("### Évaluation sur le jeu de questions-tests")
    for fichier, titre in (("tableau_recherche.csv", "Qualité de la recherche (questions du sujet)"),
                           ("tableau_incertitude.csv", "Gestion de l'incertitude, par groupe")):
        if (EVAL_DIR / fichier).exists():
            st.markdown(f"**{titre}**")
            st.dataframe(pd.read_csv(EVAL_DIR / fichier).rename(columns={"Unnamed: 0": " "}), hide_index=True)
    if (EVAL_DIR / "comparaison_recherche.png").exists():
        st.image(str(EVAL_DIR / "comparaison_recherche.png"))
