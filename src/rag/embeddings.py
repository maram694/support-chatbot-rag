"""Embeddings des chunks et des questions avec BGE-M3 (local, GPU conseillé pour les chunks).

Les passages et les questions sont encodés avec le même modèle, vecteurs normalisés :
le produit scalaire est alors la similarité cosinus.

Lancer :  python -m src.rag.embeddings
"""
import json

import numpy as np

from src.rag.config import (
    CACHE_MODELES, CHEMIN_CHUNKS_EMBEDDED, CHEMIN_CHUNKS_TABLES, CHEMIN_EMBEDDINGS, CONFIG,
    TAILLE_BATCH_EMBEDDINGS, lire_jsonl,
)


def charger_modele_embeddings(exiger_gpu=False):
    """Charge BGE-M3. exiger_gpu=True pour encoder tout le corpus (trop lent sur processeur)."""
    import torch
    from sentence_transformers import SentenceTransformer

    if exiger_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            "Aucun GPU : sur Colab, choisissez Exécution > Modifier le type d'exécution > T4 GPU, "
            "puis relancez."
        )
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    CACHE_MODELES.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(CONFIG["embed_model"], device=appareil, cache_folder=str(CACHE_MODELES))


def encoder_chunks(chunks, modele):
    """Un vecteur normalisé par chunk, dans le même ordre."""
    vecteurs = modele.encode(
        [chunk["texte"] for chunk in chunks],
        batch_size=TAILLE_BATCH_EMBEDDINGS,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vecteurs = np.asarray(vecteurs, dtype=np.float32)

    if len(vecteurs) != len(chunks):
        raise ValueError("Le nombre de vecteurs ne correspond pas au nombre de chunks.")
    return vecteurs


def encoder_question(modele, question):
    """Vecteur de la question, forme (1, dimension), prêt pour FAISS."""
    return np.asarray([modele.encode(question, normalize_embeddings=True)], dtype=np.float32)


def sauvegarder_embeddings(chunks, vecteurs):
    CHEMIN_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
    np.save(CHEMIN_EMBEDDINGS, vecteurs)
    with CHEMIN_CHUNKS_EMBEDDED.open("w", encoding="utf-8") as fichier:
        for chunk in chunks:
            fichier.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def charger_chunks_et_vecteurs():
    """Chunks et vecteurs déjà calculés (même ordre) ; vérifie qu'ils vont ensemble."""
    chunks = lire_jsonl(CHEMIN_CHUNKS_EMBEDDED)
    vecteurs = np.load(CHEMIN_EMBEDDINGS).astype(np.float32)

    if len(chunks) != len(vecteurs):
        raise ValueError("Les chunks et les vecteurs ne correspondent pas.")
    return chunks, vecteurs


def main():
    chunks = lire_jsonl(CHEMIN_CHUNKS_TABLES)
    modele = charger_modele_embeddings(exiger_gpu=True)
    vecteurs = encoder_chunks(chunks, modele)
    sauvegarder_embeddings(chunks, vecteurs)
    print("Chunks encodés :", len(chunks))
    print("Forme des embeddings :", vecteurs.shape)

    # Test : la question est encodée avec le même modèle, puis comparée aux passages
    question = "Comment charger un modèle pré-entraîné ?"
    scores = vecteurs @ encoder_question(modele, question)[0]
    print("\nTrois passages les plus proches de la question :")
    for i in np.argsort(scores)[::-1][:3]:
        print(round(float(scores[i]), 3), "|", chunks[i]["doc_id"])


if __name__ == "__main__":
    main()
