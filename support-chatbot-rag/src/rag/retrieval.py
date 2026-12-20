"""Recherche des passages : par le sens (FAISS), par les mots (BM25), ou hybride (fusion RRF).

Toutes les fonctions reçoivent `M`, le dictionnaire du moteur chargé par
rag_pipeline.charger_moteur() : chunks, index, bm25, encodeur, client.
Elles renvoient des numéros de chunks (positions dans M["chunks"]).
"""
import numpy as np

from src.rag.config import K_CANDIDATS, RRF_K
from src.rag.embeddings import encoder_question
from src.rag.vector_store import mots


def recherche_dense(M, question, k=K_CANDIDATS):
    """Recherche par le sens seulement (FAISS)."""
    q = encoder_question(M["encodeur"], question)
    return [int(i) for i in M["index"].search(q, k)[1][0] if i >= 0]


def recherche_mots(M, question, k=K_CANDIDATS):
    """Recherche par les mots exacts seulement (BM25)."""
    notes = M["bm25"].get_scores(mots(question))
    return [int(i) for i in np.argsort(notes)[::-1][:k] if notes[i] > 0]


def fusion_rrf(classements, k=K_CANDIDATS, constante=RRF_K):
    """Reciprocal Rank Fusion : chaque classement donne 1/(constante + rang) à ses passages."""
    points = {}
    for classement in classements:
        for rang, i in enumerate(classement, start=1):
            points[i] = points.get(i, 0) + 1 / (constante + rang)
    return sorted(points, key=points.get, reverse=True)[:k]


def recherche(M, question, k=K_CANDIDATS):
    """Recherche hybride : FAISS (sens) + BM25 (mots), fusionnés par RRF."""
    par_sens = recherche_dense(M, question, k)
    par_mots = recherche_mots(M, question, k)
    return fusion_rrf((par_sens, par_mots), k)
