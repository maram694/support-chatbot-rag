"""
Page « Chatbot de support ».

Cette page gère toute l'interface de conversation avec l'utilisateur :
- Affichage des questions et des réponses.
- Affichage des sources documentaires utilisées.
- Affichage du niveau de confiance.
- Collecte des avis des utilisateurs.
- Gestion de l'escalade vers un expert humain.
- Affichage de l'historique récent.

IMPORTANT :
Cette page ne contient aucune logique RAG.
Elle appelle simplement la fonction repondre() du module rag_pipeline
pour obtenir une réponse générée à partir de la documentation.
"""
# Identifiants uniques pour les messages
import uuid

# Interface Web avec Streamlit
import streamlit as st

# Récupération des statistiques du chatbot
from app_pages.statistics import stats_reelles

# Gestion des tickets et de la date actuelle
from src.rag.confidence import creer_ticket, maintenant

# Lecture et écriture des fichiers JSONL
from src.rag.config import CHEMIN_LOG, CHEMIN_RETOURS, ecrire_jsonl, lire_jsonl

# Fonctions principales du pipeline RAG
from src.rag.rag_pipeline import charger_moteur, repondre


# ============================================================
# 1. QUESTIONS EXEMPLES
# ============================================================

# Questions proposées à l'utilisateur au démarrage
QUESTIONS_EXEMPLES = [
    "Comment charger un modèle avec AutoModel ?",
    "Comment fine-tuner un modèle avec Trainer ?",
    "C'est quoi le KV cache ?",
]


# ============================================================
# 2. CHARGEMENT DU MOTEUR RAG
# ============================================================

@st.cache_resource(show_spinner="Chargement des index et des modèles (première fois seulement)...")
def moteur():
    # Charge le moteur RAG une seule fois et le conserve en cache
    return charger_moteur()


# ============================================================
# 3. FORMATAGE DE L'HEURE
# ============================================================

def heure(texte_iso):
    # Extrait les heures et les minutes d'une date ISO
    return texte_iso[11:16] if texte_iso and len(texte_iso) >= 16 else ""


# ============================================================
# 4. ENTÊTE ET STATISTIQUES
# ============================================================

def entete():
    # Affiche le titre et la présentation du chatbot
    st.markdown("""
    <div class="badge-rag">⚡ RAG intelligent • Réponses fiables et sourcées</div>
    <div class="titre">Assistant de <span>Support Technique</span></div>
    <div class="sous-titre">Posez vos questions sur <b>Hugging Face Transformers</b></div>""",
                unsafe_allow_html=True)

    # Récupère les statistiques réelles
    s = stats_reelles()

    # Affiche les statistiques sous forme de cartes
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


# ============================================================
# 5. AFFICHAGE DES SOURCES
# ============================================================

def afficher_sources(meta):
    # Vérifie si des sources sont disponibles
    if meta.get("sources"):

        # Prépare les liens vers les documents utilisés
        liens = "".join(f"<div>• <a href='{s['url']}' target='_blank'>{s['titre']}</a> "
                        f"<span style='color:#8f97c0'>[{s['n']}] {s['doc_id']}</span></div>"
                        for s in meta["sources"])

        # Affiche les sources sous la réponse
        st.markdown(f"<div class='sources'><b>Sources utilisées :</b>{liens}</div>",
                    unsafe_allow_html=True)


# ============================================================
# 6. AFFICHAGE D'UN MESSAGE DE L'ASSISTANT
# ============================================================

def message_assistant(m):
    # Récupère les métadonnées de la réponse
    meta = m["meta"]

    # Affiche le message dans une bulle de discussion
    with st.chat_message("assistant", avatar="🤖"):

        # Affiche la réponse générée
        st.markdown(m["content"])

        # Affiche les sources utilisées
        afficher_sources(meta)

        # Affiche la note du reranker si elle existe
        note = "" if meta["note"] is None else f" · note {meta['note']:.2f}"

        # Associe un texte à chaque niveau de confiance
        libelles = {
            "haute": "✔ Confiance haute",
            "moyenne": "⚠ Confiance moyenne",
            "basse": "✖ Confiance basse",
            "clarification": "❓ Précision demandée",
            "hors_sujet": "🚫 Hors sujet"
        }

        # Prépare le badge du niveau de confiance
        pill = f"<span class='pill pill-{meta['confiance']}'>{libelles.get(meta['confiance'], '')}{note}</span>"

        # Prépare le badge d'escalade si nécessaire
        escalade = "<span class='pill pill-basse'>↗ Transmis à un expert</span>" if meta["escalade"] else ""

        # Affiche les badges et l'heure
        st.markdown(f"{pill}{escalade}<div class='heure'>{m['heure']}</div>",
                    unsafe_allow_html=True)


# ============================================================
# 7. PANNEAU LATÉRAL DROIT
# ============================================================

def panneau_droit(dernier):
    # Récupère les métadonnées de la dernière réponse
    meta = dernier["meta"] if dernier else None

    # Récupère les passages documentaires utilisés
    passages = meta["passages"] if meta else []

    # Affiche les passages retrouvés
    if passages:

        # Prépare une carte pour chaque passage
        lignes = "".join(
            f"<div class='passage'><div class='num'>{i}</div><div><div class='t'>"
            f"<a href='{p['url']}' target='_blank'>{p['titre']}</a></div>"
            f"<div class='n'>{p['doc_id']} · note {p['note']:.2f}</div></div></div>"
            for i, p in enumerate(passages, 1))

    else:
        # Message affiché lorsqu'aucun passage n'est disponible
        lignes = "<div class='vide'>Les passages de la documentation utilisés apparaîtront ici.</div>"

    # Affiche le panneau des passages
    st.markdown(f"<div class='panneau'><h4>Passages retrouvés <span class='compteur'>{len(passages)}</span>"
                f"</h4>{lignes}</div>", unsafe_allow_html=True)

    # Affiche les boutons d'évaluation si une réponse existe
    if meta:

        # Détermine si la réponse nécessite une attention particulière
        incertain = meta["confiance"] in ("moyenne", "basse") or meta["escalade"]

        # Affiche le message adapté au niveau de confiance
        st.markdown(f"<div class='panneau {'alerte' if incertain else ''}'><h4>"
                    f"{'⚠️ Réponse incertaine ?' if incertain else 'Cette réponse vous aide ?'}</h4>"
                    "<div class='vide'>Votre avis améliore le suivi de la qualité.</div></div>",
                    unsafe_allow_html=True)

        # Crée deux colonnes pour les boutons d'avis
        c1, c2 = st.columns(2)

        # Enregistre l'avis positif ou négatif
        for colonne, avis, libelle in (
            (c1, "oui", "👍 Oui"),
            (c2, "non", "👎 Non")
        ):

            if colonne.button(libelle, key=f"avis_{avis}_{dernier['id']}"):

                # Sauvegarde l'avis dans le fichier JSONL
                ecrire_jsonl(CHEMIN_RETOURS, {
                    "date": maintenant().isoformat(timespec="seconds"),
                    "session": st.session_state.session,
                    "question": meta["question"],
                    "note": meta["note"],
                    "avis": avis
                })

                # Confirme l'enregistrement de l'avis
                st.toast("Merci pour votre avis !" if avis == "oui" else "Merci, votre retour est enregistré.")

        # Vérifie si un ticket existe déjà
        if meta["escalade"] or dernier.get("ticket"):
            st.success("Un ticket est ouvert pour un expert humain.")

        # Permet de contacter un expert
        elif st.button("🎧 Contacter un expert", type="primary",
                       key=f"exp_{dernier['id']}"):

            # Crée un ticket pour l'expert
            creer_ticket(meta["question"], meta["note"], "demande de l'utilisateur")

            # Marque le message comme associé à un ticket
            dernier["ticket"] = True

            # Actualise la page
            st.rerun()

    # ========================================================
    # 8. HISTORIQUE RÉCENT
    # ========================================================

    # Prépare la liste des dernières conversations sans doublons
    recents, vus = [], set()

    # Lit les journaux du plus récent au plus ancien
    for l in reversed(lire_jsonl(CHEMIN_LOG, tolerant=True)):

        # Évite d'afficher plusieurs fois la même session
        if l.get("session") not in vus:
            vus.add(l.get("session"))
            recents.append(l)

        # Limite l'historique aux trois dernières sessions
        if len(recents) == 3:
            break

    # Prépare l'affichage des conversations récentes
    items = "".join(f"<div class='recent'><span>💬 {l['question'][:34]}{'…' if len(l['question']) > 34 else ''}"
                    f"</span><small>{heure(l['date'])}</small></div>" for l in recents)

    # Affiche l'historique récent
    st.markdown(f"<div class='panneau'><h4>🕘 Historique récent</h4>"
                f"{items or '<div class=vide>Aucune conversation enregistrée.</div>'}</div>",
                unsafe_allow_html=True)


# ============================================================
# 9. FONCTION PRINCIPALE : PAGE CHATBOT
# ============================================================

def page_chat():
    # Affiche l'entête et les statistiques
    entete()

    # Initialise l'historique des messages dans la session
    st.session_state.setdefault("messages", [])

    # Crée les deux colonnes principales de la page
    colonne_chat, colonne_droite = st.columns([2.15, 1], gap="large")

    # ========================================================
    # 10. COLONNE DE CONVERSATION
    # ========================================================

    with colonne_chat:

        # Affiche un message d'accueil si la conversation est vide
        if not st.session_state.messages:

            st.markdown("<div class='accueil'><div class='gros'>👋 Bonjour ! Comment puis-je vous aider ?</div>"
                        "Essayez l'une de ces questions :</div>", unsafe_allow_html=True)

            # Affiche les questions proposées
            for q in QUESTIONS_EXEMPLES:

                # Enregistre la question sélectionnée et actualise la page
                if st.button(q, key=f"ex_{q}"):
                    st.session_state.question_suggeree = q
                    st.rerun()

        # Parcourt et affiche les anciens messages
        for m in st.session_state.messages:

            if m["role"] == "user":

                # Affiche une question envoyée par l'utilisateur
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(m["content"])
                    st.markdown(f"<span class='msg-user'></span><div class='heure' style='color:#dbe7ff'>{m['heure']}</div>",
                                unsafe_allow_html=True)

            else:
                # Affiche une réponse de l'assistant
                message_assistant(m)

    # ========================================================
    # 11. COLONNE LATÉRALE DROITE
    # ========================================================

    with colonne_droite:

        # Recherche la dernière réponse de l'assistant
        dernier = next(
            (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
            None
        )

        # Affiche les sources, les avis et l'historique
        panneau_droit(dernier)

    # ========================================================
    # 12. RÉCUPÉRATION DE LA QUESTION
    # ========================================================

    # Récupère une question saisie ou sélectionnée parmi les exemples
    question = st.chat_input("Posez votre question sur Transformers...") or st.session_state.pop(
        "question_suggeree", None)

    if question:

        # Prépare l'historique à transmettre au pipeline RAG
        historique = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        # Enregistre la question de l'utilisateur
        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "heure": maintenant().strftime("%H:%M")
        })

        # Appelle le pipeline RAG pour générer une réponse
        with st.spinner("Recherche dans la documentation..."):

            r = repondre(
                moteur(),
                question,
                historique,
                st.session_state.session
            )

        # Enregistre la réponse et ses métadonnées
        st.session_state.messages.append({
            "role": "assistant",
            "content": r["reponse"],
            "meta": r,
            "heure": maintenant().strftime("%H:%M"),
            "id": uuid.uuid4().hex[:6]
        })

        # Actualise l'interface pour afficher la nouvelle réponse
        st.rerun()
