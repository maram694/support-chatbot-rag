"""Index de recherche : FAISS (recherche par le sens) et BM25 (recherche par les mots exacts).

Les deux index utilisent les mêmes chunks, dans le même ordre : le numéro d'un résultat
est toujours la position du chunk dans la liste `chunks`.

Lancer :  python -m src.rag.vector_store   (reconstruit et enregistre faiss.index)
"""
import re

import faiss
from rank_bm25 import BM25Okapi

from src.rag.config import CHEMIN_FAISS


def mots(texte):
    return re.findall(r"\w+", texte.lower())


def construire_index_faiss(vecteurs):
    """Index exact par produit scalaire (= cosinus, car les vecteurs sont normalisés)."""
    index = faiss.IndexFlatIP(vecteurs.shape[1])
    index.add(vecteurs)
    return index


def construire_bm25(chunks):
    return BM25Okapi([mots(c["texte"]) for c in chunks])


def sauvegarder_index(index, chemin=CHEMIN_FAISS):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(chemin))


def charger_ou_construire_index(vecteurs, chemin=CHEMIN_FAISS):
    """Recharge faiss.index s'il correspond aux vecteurs, sinon le reconstruit."""
    if chemin.exists():
        index = faiss.read_index(str(chemin))
        if index.ntotal == len(vecteurs):
            return index
    return construire_index_faiss(vecteurs)


def main():
    from src.rag.embeddings import charger_chunks_et_vecteurs

    chunks, vecteurs = charger_chunks_et_vecteurs()
    index = construire_index_faiss(vecteurs)
    construire_bm25(chunks)   # vérifie que BM25 se construit sur ces chunks
    sauvegarder_index(index)
    print("Index FAISS enregistré :", CHEMIN_FAISS, f"({index.ntotal} vecteurs)")


if __name__ == "__main__":
    main()
