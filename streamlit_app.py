"""Assistant de support technique : Hugging Face Transformers (interface Streamlit).

Cahier des charges, projet 3 (§7.3) : chat, historique de conversation, score de confiance,
suggestion d'escalade vers un humain, journal des requêtes.

Ce fichier ne fait que : mise en page, menu latéral, choix de la page.
Toute la logique RAG est dans src/rag/ (appelée par app_pages/chat.py).

Lancer :  streamlit run streamlit_app.py
"""
import uuid

import streamlit as st

from app_pages.chat import page_chat
from app_pages.history import page_historique
from app_pages.statistics import page_stats
from src.rag.config import CHEMIN_LOG, lire_jsonl

st.set_page_config(page_title="Support Technique · Hugging Face Transformers",
                   page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

# ======================================================================
# STYLE (thème sombre violet, comme la maquette)
# ======================================================================
CSS = """
<style>
.stApp {background: radial-gradient(1100px 520px at 75% -8%, #1d2255 0%, #0a0d1f 58%); color:#e8eaf6;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.6rem; padding-bottom: 6rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#11173f 0%,#0b1030 100%);
    border-right: 1px solid rgba(255,255,255,.07);}
[data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}
h1,h2,h3,h4,p,span,label,div {font-family: "Inter","Segoe UI",system-ui,sans-serif;}

.logo {text-align:center; margin: 4px 0 18px 0;}
.logo .rond {width:84px; height:84px; margin:0 auto 10px; border-radius:50%; display:flex; align-items:center;
    justify-content:center; font-size:44px; background: radial-gradient(circle at 30% 25%,#5b7cff,#2a2f8f);
    box-shadow: 0 0 28px rgba(99,102,241,.55);}
.logo .nom {font-size:1.7rem; font-weight:800; color:#fff;}
.logo .sous {font-size:.9rem; color:#aab1d6;}

/* menu de navigation */
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {gap: 4px;}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {width:100%;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {width:100%; border-radius: 12px; padding: 11px 14px;
    cursor:pointer; background: transparent; margin: 0; box-sizing: border-box;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background: rgba(124,92,255,.15);}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
    background: linear-gradient(90deg,#6d5cff,#7c6cff); box-shadow: 0 6px 18px rgba(109,92,255,.35);}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {font-size: 1rem; font-weight: 600; color:#e8eaf6;}
[data-testid="stToolbar"], [data-testid="stDeployButton"], #MainMenu {display:none !important;}

.statut {background: rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); border-radius:14px;
    padding: 12px 14px; margin-top: 14px; font-size:.85rem; color:#aab1d6;}
.statut b {color:#4ade80; font-size:.95rem;}
.pied {display:flex; align-items:center; gap:10px; margin-top:22px; color:#fff; font-weight:700;}
.pied small {display:block; color:#aab1d6; font-weight:400;}

/* en-tête */
.titre {font-size: 2.6rem !important; font-weight: 800; line-height: 1.15; color:#fff; margin:0;}
.titre span {background: linear-gradient(90deg,#8b7bff,#b6a8ff); -webkit-background-clip:text;
    -webkit-text-fill-color: transparent;}
.sous-titre {font-size:1.15rem !important; color:#aab1d6; margin: 6px 0 14px;}
.sous-titre b {color:#8b9bff;}
.badge-rag {display:inline-block; float:right; background: rgba(255,255,255,.06);
    border:1px solid rgba(255,255,255,.1); border-radius:14px; padding:12px 18px; font-size:.9rem; color:#dfe3ff;}

/* cartes de statistiques */
.cartes {display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin: 6px 0 18px;}
.carte {background: linear-gradient(135deg, rgba(255,255,255,.07), rgba(255,255,255,.02));
    border:1px solid rgba(255,255,255,.09); border-radius:16px; padding:14px 18px; display:flex; gap:14px;
    align-items:center;}
.carte .ico {font-size:1.9rem; width:52px; height:52px; border-radius:14px; display:flex;
    align-items:center; justify-content:center; background: rgba(124,108,255,.18);}
.carte .val {font-size:1.9rem; font-weight:800; color:#fff; line-height:1.1;}
.carte .lib {font-size:.85rem; color:#aab1d6;}

/* panneaux */
.panneau {background: linear-gradient(135deg, rgba(255,255,255,.06), rgba(255,255,255,.02));
    border:1px solid rgba(255,255,255,.09); border-radius:16px; padding:14px 16px; margin-bottom:14px;}
.panneau h4 {margin:0 0 10px 0; font-size:1.05rem; color:#fff; display:flex; justify-content:space-between;
    align-items:center;}
.compteur {background:#6d5cff; border-radius:50%; width:26px; height:26px; display:inline-flex;
    align-items:center; justify-content:center; font-size:.8rem; font-weight:700;}
.passage {display:flex; gap:10px; padding:9px 0; border-top:1px solid rgba(255,255,255,.07);}
.passage:first-of-type {border-top:none;}
.passage .num {background:#4b3fc7; border-radius:50%; min-width:24px; height:24px; display:flex;
    align-items:center; justify-content:center; font-size:.78rem; font-weight:700;}
.passage .t {font-size:.92rem; color:#f1f3ff;} .passage .t a {color:#f1f3ff; text-decoration:none;}
.passage .n {font-size:.8rem; color:#4ade80;}
.vide {color:#8f97c0; font-size:.9rem;}
.alerte {border-color: rgba(250,204,21,.45); background: rgba(250,204,21,.07);}
.recent {display:flex; justify-content:space-between; padding:7px 0; font-size:.9rem; color:#dfe3ff;
    border-top:1px solid rgba(255,255,255,.07);} .recent small {color:#8f97c0;}

/* conversation */
[data-testid="stChatMessage"] {background: #151a3a; border:1px solid rgba(255,255,255,.09);
    border-radius:18px; padding: 14px 18px; margin-bottom: 12px; max-width: 88%;}
[data-testid="stChatMessage"]:has(.msg-user) {
    background: linear-gradient(90deg,#1d4ed8,#2563eb); border-color: transparent; margin-left:auto;
    flex-direction: row-reverse; max-width: 70%;}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {color:#f1f3ff; font-size:1rem;}
[data-testid="stChatMessage"]:has(.msg-user) p {color:#ffffff; font-weight:500;}
[data-testid="stChatMessage"] pre {background:#0a0e22 !important; border:1px solid rgba(255,255,255,.1);
    border-radius:10px; overflow-x:auto;}
/* code : texte clair sur fond sombre (sinon le code est quasi invisible) */
[data-testid="stChatMessage"] pre, [data-testid="stChatMessage"] pre code,
[data-testid="stChatMessage"] pre code span {color:#e8eaf6 !important; background: transparent !important;
    font-size:.92rem;}
[data-testid="stChatMessage"] p code, [data-testid="stChatMessage"] li code {background: rgba(255,255,255,.14) !important;
    color:#dbe2ff !important; border-radius:6px; padding: 1px 6px;}
.heure {font-size:.78rem; color:#98a0cc; margin-top:4px;}
.pill {display:inline-block; border-radius:999px; padding:4px 12px; font-size:.82rem; font-weight:600;
    margin-right:6px;}
.pill-haute {background: rgba(74,222,128,.14); color:#4ade80; border:1px solid rgba(74,222,128,.4);}
.pill-moyenne {background: rgba(250,204,21,.12); color:#facc15; border:1px solid rgba(250,204,21,.4);}
.pill-basse {background: rgba(248,113,113,.12); color:#f87171; border:1px solid rgba(248,113,113,.4);}
.pill-clarification {background: rgba(96,165,250,.12); color:#60a5fa; border:1px solid rgba(96,165,250,.4);}
.pill-hors_sujet {background: rgba(148,163,184,.14); color:#cbd5e1; border:1px solid rgba(148,163,184,.45);}
.sources {border-top:1px solid rgba(255,255,255,.12); margin: 10px 0 12px; padding-top:8px; font-size:.9rem; color:#e8eaf6;}
.sources b {color:#fff;}
.sources a {color:#8fa8ff;}
.accueil {text-align:center; padding: 38px 10px 18px; color:#aab1d6;}
.accueil .gros {font-size:1.25rem; color:#fff; font-weight:700; margin-bottom:6px;}

/* boutons et saisie */
.stButton, [data-testid="stButton"], .stButton > button, [data-testid="stButton"] > button {width: 100% !important;}
[data-testid="stElementContainer"]:has(> [data-testid="stButton"]) {width: 100% !important;}
.stButton > button {border-radius: 12px; font-weight: 600; border: 1px solid rgba(255,255,255,.14);
    background: rgba(255,255,255,.05); color:#f1f3ff;}
.stButton > button:hover {border-color:#8b7bff; color:#fff; background: rgba(124,108,255,.2);}
.stButton > button[kind="primary"] {background: linear-gradient(90deg,#6d5cff,#8b6cff); border:none; color:#fff;}
/* zone de saisie : fond sombre, texte clair et net (le thème par défaut la rendait blanche) */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: #0a0d1f !important;}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div,
[data-testid="stChatInput"] div[data-baseweb="textarea"], [data-testid="stChatInput"] div[data-baseweb="base-input"] {
    background: #1b2150 !important; border-radius: 16px;}
[data-testid="stChatInput"] {border: 1.5px solid rgba(139,123,255,.75);}
[data-testid="stChatInput"]:focus-within {border-color: #8b7bff !important; box-shadow: 0 0 0 1px #8b7bff !important;}
[data-testid="stChatInput"] * {outline: none !important;}
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"] {border: none !important; box-shadow: none !important;}
[data-testid="stChatInput"] textarea {
    background: transparent !important; color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
    caret-color: #ffffff; font-size: 1.05rem; font-weight: 500;}
[data-testid="stChatInput"] textarea::placeholder {
    color: #b4bbe6 !important; -webkit-text-fill-color: #b4bbe6 !important; opacity: 1;}
[data-testid="stChatInput"] button {background: #6d5cff !important; color: #fff !important;}
[data-testid="stChatInput"] button svg {fill: #fff !important;}
[data-testid="stDataFrame"] {border-radius: 12px;}
</style>
"""


# ======================================================================
# MENU LATÉRAL ET PAGE « À PROPOS »
# ======================================================================
def barre_laterale():
    with st.sidebar:
        st.markdown("""<div class="logo"><div class="rond">🤖</div><div class="nom">Support AI</div>
            <div class="sous">Hugging Face Transformers</div></div>""", unsafe_allow_html=True)
        page = st.radio("Navigation", ["💬  Chatbot de support", "🕘  Historique",
                                       "📊  Statistiques", "ℹ️  À propos"], label_visibility="collapsed")
        if st.button("➕ Nouvelle conversation"):
            st.session_state.messages = []
            st.session_state.session = uuid.uuid4().hex[:8]
            st.rerun()
        journal = lire_jsonl(CHEMIN_LOG, tolerant=True)
        derniere = journal[-1]["date"].replace("T", " ")[:16] if journal else "aucune pour l'instant"
        st.markdown(f"""<div class="statut"><b>● Système en ligne</b><br>Dernière requête :<br>{derniere}</div>
            <div class="pied">🤗 <div>Hugging Face<small>Transformers</small></div></div>""",
                    unsafe_allow_html=True)
    return page


def page_apropos():
    st.markdown("<div class='titre'>À <span>propos</span></div>", unsafe_allow_html=True)
    st.markdown("""
**Assistant de support technique** pour la documentation officielle de Hugging Face Transformers
(projet NLP n°3 : chatbot de support client).

**Pipeline d'une question**
1. *Compréhension* : correction des fautes, traduction en anglais, prise en compte de l'historique ;
   une question trop vague déclenche une demande de précision, une question sans rapport avec
   Transformers est refusée (« hors sujet », sans ticket).
2. *Recherche hybride* : FAISS (sens, embeddings BGE-M3) + BM25 (mots exacts), fusion RRF, 30 candidats.
3. *Reranking* local (Qwen3-Reranker-0.6B) : les 5 meilleurs passages, avec une note (logit : plus elle est haute, mieux c'est).
4. *Confiance* : haute, moyenne ou basse selon la meilleure note ; en confiance basse, pas de réponse
   mais un ticket pour un expert humain.
5. *Réponse* du LLM en français, uniquement à partir des passages, avec citations `[1]`.
6. *Journal* de chaque requête (`logs/requetes.jsonl`) et des tickets (`logs/tickets.jsonl`).

**Limites** : seuils de confiance calibrés sur un petit jeu de questions ; la note du reranker n'est
pas une probabilité ; corpus en anglais ; le LLM peut se tromper, d'où les sources affichées.
""")


# ======================================================================
# PROGRAMME PRINCIPAL
# ======================================================================
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("session", uuid.uuid4().hex[:8])
page = barre_laterale()
if "Chatbot" in page:
    page_chat()
elif "Historique" in page:
    page_historique()
elif "Statistiques" in page:
    page_stats()
else:
    page_apropos()
