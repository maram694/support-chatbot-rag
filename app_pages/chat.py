"""Page « Chatbot de support » : conversation, passages retrouvés, avis, escalade.

Cette page ne contient AUCUNE logique RAG : elle appelle src.rag.rag_pipeline.repondre().
"""
import uuid

import streamlit as st

from app_pages.statistics import stats_reelles
from src.rag.confidence import creer_ticket, maintenant
from src.rag.config import CHEMIN_LOG, CHEMIN_RETOURS, ecrire_jsonl, lire_jsonl
from src.rag.rag_pipeline import charger_moteur, repondre

QUESTIONS_EXEMPLES = [
    "Comment charger un modèle avec AutoModel ?",
    "Comment fine-tuner un modèle avec Trainer ?",
    "C'est quoi le KV cache ?",
]


@st.cache_resource(show_spinner="Chargement des index et des modèles (première fois seulement)...")
def moteur():
    """Charge le moteur RAG une seule fois (index, modèle d'embeddings, client LLM)."""
    # Le cache Streamlit évite de reconstruire les index coûteux à chaque rerender.
    return charger_moteur()


def heure(texte_iso):
    # Affiche uniquement l'heure afin de garder les timestamps lisibles dans l'interface.
    return texte_iso[11:16] if texte_iso and len(texte_iso) >= 16 else ""

def entete():
    # Présente le titre de la page et les indicateurs globaux de qualité.
    st.markdown("""
    <div class="badge-rag">⚡ RAG intelligent • Réponses fiables et sourcées</div>
    <div class="titre">Assistant de <span>Support Technique</span></div>
    <div class="sous-titre">Posez vos questions sur <b>Hugging Face Transformers</b></div>""",
                unsafe_allow_html=True)
    s = stats_reelles()
    st.markdown(f"""
    <div class="cartes">
      <div class="carte"><div class="ico">🎯</div><div><div class="val">{s['hit']}</div>
        <div class="lib">Bonne page trouvée (évaluation, Hit@5)</div></div></div>
      <div class="carte"><div class="ico">🛡️</div><div><div class="val">{s['haute']}</div>
        <div class="lib">Réponses en confiance haute</div></div></div>
      <div class="carte"><div class="ico">⏱️</div><div><div class="val">{s['temps']}</div>
        <div class="lib">Temps de réponse moyen</div></div></div>
      <div class="carte"><div class="ico">💬</div><div><div class="val">{s['n']}</div>
        <div class="lib">Questions traitées</div></div></div>
    </div>""", unsafe_allow_html=True)

def afficher_sources(meta):
    # N'affiche les sources que lorsqu'au moins une référence a été retournée.
    if meta.get("sources"):
        liens = "".join(f"<div>• <a href='{s['url']}' target='_blank'>{s['titre']}</a> "
                        f"<span style='color:#8f97c0'>[{s['n']}] {s['doc_id']}</span></div>"
                        for s in meta["sources"])
        st.markdown(f"<div class='sources'><b>Sources utilisées :</b>{liens}</div>", unsafe_allow_html=True)

def message_assistant(m):
    meta = m["meta"]
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(m["content"])
        afficher_sources(meta)
        # Le niveau de confiance est traduit en libellé et complété par la note du reranker.
        note = "" if meta["note"] is None else f" · note {meta['note']:.2f}"
        libelles = {"haute": "✔ Confiance haute", "moyenne": "⚠ Confiance moyenne",
                    "basse": "✖ Confiance basse", "clarification": "❓ Précision demandée",
                    "hors_sujet": "🚫 Hors sujet"}
        pill = f"<span class='pill pill-{meta['confiance']}'>{libelles.get(meta['confiance'], '')}{note}</span>"
        escalade = "<span class='pill pill-basse'>↗ Transmis à un expert</span>" if meta["escalade"] else ""
        st.markdown(f"{pill}{escalade}<div class='heure'>{m['heure']}</div>", unsafe_allow_html=True)

def panneau_droit(dernier):
    """Colonne de droite : passages retrouvés, avis, escalade, historique récent."""
    meta = dernier["meta"] if dernier else None
    passages = meta["passages"] if meta else []
    # Convertit les passages retrouvés en cartes cliquables vers leur documentation.
    if passages:
        lignes = "".join(
            f"<div class='passage'><div class='num'>{i}</div><div><div class='t'>"
            f"<a href='{p['url']}' target='_blank'>{p['titre']}</a></div>"
            f"<div class='n'>{p['doc_id']} · note {p['note']:.2f}</div></div></div>"
            for i, p in enumerate(passages, 1))
    else:
        lignes = "<div class='vide'>Les passages de la documentation utilisés apparaîtront ici.</div>"
    st.markdown(f"<div class='panneau'><h4>Passages retrouvés <span class='compteur'>{len(passages)}</span>"
                f"</h4>{lignes}</div>", unsafe_allow_html=True)

    if meta:
        # Les avis sont prioritaires sur les réponses incertaines ou déjà escaladées.
        incertain = meta["confiance"] in ("moyenne", "basse") or meta["escalade"]
        st.markdown(f"<div class='panneau {'alerte' if incertain else ''}'><h4>"
                    f"{'⚠️ Réponse incertaine ?' if incertain else 'Cette réponse vous aide ?'}</h4>"
                    "<div class='vide'>Votre avis améliore le suivi de la qualité.</div></div>",
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for colonne, avis, libelle in ((c1, "oui", "👍 Oui"), (c2, "non", "👎 Non")):
            if colonne.button(libelle, key=f"avis_{avis}_{dernier['id']}"):
                # Enregistre un retour utilisateur associé à la question courante.
                ecrire_jsonl(CHEMIN_RETOURS, {
                    "date": maintenant().isoformat(timespec="seconds"), "session": st.session_state.session,
                    "question": meta["question"], "note": meta["note"], "avis": avis})
                st.toast("Merci pour votre avis !" if avis == "oui" else "Merci, votre retour est enregistré.")
        if meta["escalade"] or dernier.get("ticket"):
            st.success("Un ticket est ouvert pour un expert humain.")
        elif st.button("🎧 Contacter un expert", type="primary",
                       key=f"exp_{dernier['id']}"):
            creer_ticket(meta["question"], meta["note"], "demande de l'utilisateur")
            dernier["ticket"] = True
            st.rerun()

    recents, vus = [], set()
    # Parcourt les logs du plus récent au plus ancien pour garder une conversation par session.
    for l in reversed(lire_jsonl(CHEMIN_LOG, tolerant=True)):
        if l.get("session") not in vus:
            vus.add(l.get("session"))
            recents.append(l)
        if len(recents) == 3:
            break
    items = "".join(f"<div class='recent'><span>💬 {l['question'][:34]}{'…' if len(l['question']) > 34 else ''}"
                    f"</span><small>{heure(l['date'])}</small></div>" for l in recents)
    st.markdown(f"<div class='panneau'><h4>🕘 Historique récent</h4>"
                f"{items or '<div class=vide>Aucune conversation enregistrée.</div>'}</div>",
                unsafe_allow_html=True)

def page_chat():
    entete()
    st.session_state.setdefault("messages", [])
    colonne_chat, colonne_droite = st.columns([2.15, 1], gap="large")

    with colonne_chat:
        # Propose des questions de démarrage uniquement quand l'historique est vide.
        if not st.session_state.messages:
            st.markdown("<div class='accueil'><div class='gros'>👋 Bonjour ! Comment puis-je vous aider ?</div>"
                        "Essayez l'une de ces questions :</div>", unsafe_allow_html=True)
            for q in QUESTIONS_EXEMPLES:
                if st.button(q, key=f"ex_{q}"):
                    st.session_state.question_suggeree = q
                    st.rerun()
        for m in st.session_state.messages:
            if m["role"] == "user":
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(m["content"])
                    st.markdown(f"<span class='msg-user'></span><div class='heure' style='color:#dbe7ff'>{m['heure']}</div>",
                                unsafe_allow_html=True)
            else:
                message_assistant(m)

    with colonne_droite:
        dernier = next((m for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)
        panneau_droit(dernier)

    question = st.chat_input("Posez votre question sur Transformers...") or st.session_state.pop(
        "question_suggeree", None)
    if question:
        # Conserve l'historique de conversation sous une forme adaptée au pipeline RAG.
        historique = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question,
                                          "heure": maintenant().strftime("%H:%M")})
        with st.spinner("Recherche dans la documentation..."):
            r = repondre(moteur(), question, historique, st.session_state.session)
        st.session_state.messages.append({"role": "assistant", "content": r["reponse"], "meta": r,
                                          "heure": maintenant().strftime("%H:%M"), "id": uuid.uuid4().hex[:6]})
        st.rerun()
