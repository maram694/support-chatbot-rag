"""Tests de la recherche avec un faux moteur (sans GPU, sans API)."""
import numpy as np

from src.rag.retrieval import fusion_rrf, recherche, recherche_dense, recherche_mots
from src.rag.vector_store import construire_bm25, construire_index_faiss

CHUNKS = [
    {"texte": "load a model with AutoModel from_pretrained"},
    {"texte": "fine-tune a model with the Trainer class"},
    {"texte": "tokenizer padding of a batch"},
]
VECTEURS = np.eye(3, dtype=np.float32)       # un axe par chunk


class FauxEncodeur:
    """Encode « automodel » vers l'axe 0, « trainer » vers l'axe 1, le reste vers l'axe 2."""
    def encode(self, question, normalize_embeddings=True):
        if "automodel" in question.lower():
            return VECTEURS[0]
        if "trainer" in question.lower():
            return VECTEURS[1]
        return VECTEURS[2]


def faux_moteur():
    return {"chunks": CHUNKS, "index": construire_index_faiss(VECTEURS),
            "bm25": construire_bm25(CHUNKS), "encodeur": FauxEncodeur()}


def test_fusion_rrf_favorise_les_passages_presents_dans_les_deux_classements():
    assert fusion_rrf(([1, 2, 3], [3, 1]))[:2] == [1, 3]


def test_recherche_dense_trouve_le_bon_chunk():
    assert recherche_dense(faux_moteur(), "AutoModel ?", k=1) == [0]


def test_recherche_mots_ignore_les_notes_nulles():
    assert recherche_mots(faux_moteur(), "Trainer", k=3) == [1]


def test_recherche_hybride():
    assert recherche(faux_moteur(), "Trainer", k=2)[0] == 1
