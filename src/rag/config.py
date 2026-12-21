"""Configuration centrale : chemins, modèles, paramètres de recherche, seuils de confiance.

Tout ce qui peut changer d'un environnement à l'autre (Colab, PC, serveur) est ici.
Le dossier de travail se règle avec la variable d'environnement SUPPORT_RAG_DIR
(par défaut : la racine du dépôt). La clé NVIDIA n'est jamais écrite dans un fichier :
elle vient de la variable d'environnement NVIDIA_API_KEY (ou des Secrets Colab).
"""
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

# ======================================================================
# 1. CHEMINS
# ======================================================================
BASE_DIR = Path(os.environ.get("SUPPORT_RAG_DIR", Path(__file__).resolve().parents[2]))
# Dossier de cache des modèles téléchargés (BGE-M3, reranker). Sur Colab, un dossier LOCAL est plus
# fiable que Drive (un téléchargement coupé sur Drive laisse un fichier corrompu).
CACHE_MODELES = Path(os.environ.get("SUPPORT_RAG_MODELS", BASE_DIR / "models"))
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR = BASE_DIR / "logs"
EVAL_DIR = BASE_DIR / "eval"
MODELS_DIR = BASE_DIR / "models"
CHEMIN_CONFIG = BASE_DIR / "config.json"

# Corpus
CHEMIN_MANIFEST = RAW_DIR / "manifest.csv"
CHEMIN_CLEAN = PROCESSED_DIR / "docs_clean.jsonl"
CHEMIN_SELECTION = PROCESSED_DIR / "docs_selected.jsonl"
CHEMIN_CHUNKS = PROCESSED_DIR / "chunks.jsonl"
CHEMIN_CHUNKS_TABLES = PROCESSED_DIR / "chunks_tables.jsonl"

# Index
CHEMIN_EMBEDDINGS = PROCESSED_DIR / "embeddings.npy"
CHEMIN_CHUNKS_EMBEDDED = PROCESSED_DIR / "chunks_embedded.jsonl"
CHEMIN_FAISS = PROCESSED_DIR / "faiss.index"

# Journaux
CHEMIN_LOG = LOGS_DIR / "requetes.jsonl"
CHEMIN_TICKETS = LOGS_DIR / "tickets.jsonl"
CHEMIN_RETOURS = LOGS_DIR / "retours.jsonl"

# Évaluation
CHEMIN_QUESTIONS = EVAL_DIR / "questions.json"
CHEMIN_RESULTATS = EVAL_DIR / "resultats.jsonl"

FUSEAU = ZoneInfo("Africa/Tunis")

# ======================================================================
# 2. CORPUS (version figée de la documentation, pour des résultats reproductibles)
# ======================================================================
REPO_URL = "https://github.com/huggingface/transformers.git"
REPO_DIR = RAW_DIR / "transformers_repo"
DOCS_DIR = REPO_DIR / "docs/source/en"
COMMIT = "63f77e915d50c9a189b0a6432304a7fc226fb73f"
EXTENSIONS_DOCS = {".md", ".mdx", ".rst"}
URL_DOCS = "https://huggingface.co/docs/transformers/main/en"

# ======================================================================
# 3. MODÈLES ET PARAMÈTRES
# ======================================================================
CONFIG_DEFAUT = {
    "llm_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "embed_model": "BAAI/bge-m3",  # embeddings locaux (GPU conseillé)
    "rerank_model": "Qwen/Qwen3-Reranker-0.6B",  # reranker local (cross-encoder, GPU conseillé)
    "base_url": "https://integrate.api.nvidia.com/v1",
}

TAILLE_MAX_MOTS = 220   # taille cible d'un chunk (les blocs de code ne sont jamais coupés)
K_CANDIDATS = 30        # passages gardés par la recherche hybride
K_FINAL = 5             # passages gardés après reranking
ECART_PASSAGES = 1.5    # le LLM ne reçoit que les passages dont la note est >= meilleure note - 1,5
MIN_PASSAGES = 2        # ... mais au moins 2 passages (si le reranker en a donné 2)
RRF_K = 60              # constante de la fusion RRF
TAILLE_BATCH_EMBEDDINGS = 8

MAX_TOKENS_COMPREHENSION = 150
MAX_TOKENS_REPONSE = 700    # une réponse ciblée tient largement dedans

# Seuils de confiance sur la MEILLEURE note du reranker Qwen3-Reranker-0.6B.
# La note est une différence de logits « oui - non » : plus elle est haute, plus le passage répond à
# la question ; des valeurs négatives sont normales. L'échelle est PROPRE à chaque reranker : les
# seuils de BGE ou de NVIDIA ne valent pas pour Qwen.
#   note >= SEUIL_HAUT              confiance haute
#   SEUIL_BAS <= note < SEUIL_HAUT  confiance moyenne (réponse avec avertissement)
#   note < SEUIL_BAS                confiance basse -> pas de réponse, escalade vers un humain
# Mesures de la dernière évaluation (Qwen) : questions du sujet >= 3,0 ; questions sur Hugging Face
# absentes de la documentation <= -1,0. Les seuils sont placés à égale distance de ces deux groupes.
# Valeurs PROVISOIRES : à confirmer avec evaluation.calibrer_seuils() (13 questions hors périmètre
# mesurées directement, sans passer par le LLM) puis avec le balayage de seuils.
SEUIL_HAUT = 4.1
SEUIL_BAS = 4.1


def charger_config():
    """Valeurs par défaut + config.json (qui garde par exemple corpus_commit)."""
    config = dict(CONFIG_DEFAUT)
    if CHEMIN_CONFIG.exists():
        ancienne = json.loads(CHEMIN_CONFIG.read_text(encoding="utf-8"))
        config = {**ancienne, **config}   # conserver les clés déjà enregistrées
    return config


CONFIG = charger_config()


def enregistrer_config(cle, valeur):
    """Ajoute ou met à jour une clé de config.json (ex. corpus_commit)."""
    CONFIG[cle] = valeur
    CHEMIN_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_CONFIG.write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")


def creer_dossiers():
    for dossier in (RAW_DIR, PROCESSED_DIR, LOGS_DIR, EVAL_DIR, MODELS_DIR):
        dossier.mkdir(parents=True, exist_ok=True)


def cle_nvidia():
    """Clé API NVIDIA : variable d'environnement, sinon Secrets Colab. Jamais écrite sur disque."""
    cle = os.environ.get("NVIDIA_API_KEY")
    if not cle:
        try:
            from google.colab import userdata
            cle = userdata.get("NVIDIA_API_KEY")
        except Exception:
            cle = None
    if not cle:
        raise RuntimeError(
            "Clé NVIDIA introuvable : définissez la variable d'environnement NVIDIA_API_KEY "
            "(ou ajoutez le secret NVIDIA_API_KEY dans Colab)."
        )
    os.environ["NVIDIA_API_KEY"] = cle
    return cle


# ======================================================================
# 4. UTILITAIRES JSONL (utilisés par tout le pipeline)
# ======================================================================
def lire_jsonl(chemin, tolerant=False):
    """Lit un fichier JSONL. tolerant=True : fichier absent -> [], lignes abîmées ignorées
    (pour les journaux). Pour les données du pipeline, le mode strict signale toute anomalie."""
    chemin = Path(chemin)
    if tolerant and not chemin.exists():
        return []
    lignes = []
    with chemin.open(encoding="utf-8") as f:
        for ligne in f:
            if not ligne.strip():
                continue
            try:
                lignes.append(json.loads(ligne))
            except ValueError:
                if not tolerant:
                    raise
    return lignes


def ecrire_jsonl(chemin, ligne):
    """Ajoute une ligne JSON à la fin d'un fichier JSONL (crée le dossier si besoin)."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
