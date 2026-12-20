"""Reclassement des passages avec un cross-encoder LOCAL (BAAI/bge-reranker-v2-m3).

Il remplace le reranker NVIDIA, indisponible (erreur 400 : DEGRADED). Les notes sont des
logits : elles servent a classer les passages, ce ne sont pas des pourcentages.
L'ancienne version NVIDIA est conservee dans reranker_nvidia.py.
"""
import torch
from sentence_transformers import CrossEncoder

from src.rag.config import K_CANDIDATS, K_FINAL, MODELS_DIR
from src.rag.retrieval import recherche

_MODELE = None


def charger_reranker():
    """Charge le cross-encoder une seule fois."""
    global _MODELE
    if _MODELE is None:
        appareil = "cuda" if torch.cuda.is_available() else "cpu"
        _MODELE = CrossEncoder("BAAI/bge-reranker-v2-m3", device=appareil,
                               max_length=512, cache_folder=str(MODELS_DIR))
    return _MODELE


def reranker(M, question, k=K_FINAL):
    """Recherche hybride (30 candidats), puis reranking : renvoie les k meilleurs (chunk, note)."""
    candidats = recherche(M, question, k=K_CANDIDATS)
    notes = charger_reranker().predict(
        [(question, M["chunks"][i]["texte"]) for i in candidats],
        batch_size=16, activation_fn=torch.nn.Identity())
    classes = sorted(zip(candidats, notes), key=lambda x: x[1], reverse=True)[:k]
    return [(int(i), float(n)) for i, n in classes]
