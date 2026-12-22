"""Embeddings des chunks et des questions avec BGE-M3 (local, GPU conseillé pour les chunks).

Les passages et les questions sont encodés avec le même modèle, vecteurs normalisés :
le produit scalaire est alors la similarité cosinus.

Lancer :  python -m src.rag.embeddings
"""

# Gestion des fichiers JSON
import json

# Calcul et manipulation des vecteurs numériques
import numpy as np

# Importation des chemins et paramètres de configuration
from src.rag.config import (
    CACHE_MODELES, CHEMIN_CHUNKS_EMBEDDED, CHEMIN_CHUNKS_TABLES, CHEMIN_EMBEDDINGS, CONFIG,
    TAILLE_BATCH_EMBEDDINGS, lire_jsonl,
)


# ============================================================
# 1. CHARGEMENT DU MODÈLE BGE-M3
# ============================================================

def charger_modele_embeddings(exiger_gpu=False):
    """Charge le modèle BGE-M3 pour encoder les textes."""

    # Importe PyTorch et Sentence Transformers
    import torch
    from sentence_transformers import SentenceTransformer

    # Vérifie si un GPU est obligatoire et disponible
    if exiger_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            "Aucun GPU : sur Colab, choisissez Exécution > Modifier le type d'exécution > T4 GPU, "
            "puis relancez."
        )

    # Sélectionne le GPU ou le processeur
    appareil = "cuda" if torch.cuda.is_available() else "cpu"

    # Crée le dossier de cache des modèles
    CACHE_MODELES.mkdir(parents=True, exist_ok=True)

    # Charge le modèle BGE-M3
    return SentenceTransformer(
        CONFIG["embed_model"],
        device=appareil,
        cache_folder=str(CACHE_MODELES)
    )


# ============================================================
# 2. ENCODAGE DES CHUNKS
# ============================================================

def encoder_chunks(chunks, modele):
    """Transforme les passages documentaires en vecteurs normalisés."""

    # Encode tous les chunks par lots et normalise les vecteurs
    vecteurs = modele.encode(
        [chunk["texte"] for chunk in chunks],
        batch_size=TAILLE_BATCH_EMBEDDINGS,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Convertit les vecteurs au format numérique float32
    vecteurs = np.asarray(vecteurs, dtype=np.float32)

    # Vérifie que chaque chunk possède un vecteur
    if len(vecteurs) != len(chunks):
        raise ValueError("Le nombre de vecteurs ne correspond pas au nombre de chunks.")

    return vecteurs


# ============================================================
# 3. ENCODAGE D'UNE QUESTION
# ============================================================

def encoder_question(modele, question):
    """Transforme une question en vecteur prêt pour FAISS."""

    # Encode et normalise la question avec le même modèle
    return np.asarray(
        [modele.encode(question, normalize_embeddings=True)],
        dtype=np.float32
    )


# ============================================================
# 4. SAUVEGARDE DES EMBEDDINGS
# ============================================================

def sauvegarder_embeddings(chunks, vecteurs):

    # Crée le dossier de destination si nécessaire
    CHEMIN_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarde les vecteurs dans un fichier NPY
    np.save(CHEMIN_EMBEDDINGS, vecteurs)

    # Sauvegarde les chunks dans un fichier JSONL
    with CHEMIN_CHUNKS_EMBEDDED.open("w", encoding="utf-8") as fichier:
        for chunk in chunks:
            fichier.write(json.dumps(chunk, ensure_ascii=False) + "\n")


# ============================================================
# 5. CHARGEMENT DES CHUNKS ET DES VECTEURS
# ============================================================

def charger_chunks_et_vecteurs():
    """Charge les chunks et leurs embeddings déjà calculés."""

    # Récupère les chunks et les vecteurs sauvegardés
    chunks = lire_jsonl(CHEMIN_CHUNKS_EMBEDDED)
    vecteurs = np.load(CHEMIN_EMBEDDINGS).astype(np.float32)

    # Vérifie que chaque chunk possède un vecteur correspondant
    if len(chunks) != len(vecteurs):
        raise ValueError("Les chunks et les vecteurs ne correspondent pas.")

    return chunks, vecteurs


# ============================================================
# 6. FONCTION PRINCIPALE ET TEST DE SIMILARITÉ
# ============================================================

def main():

    # Charge les chunks issus de la documentation
    chunks = lire_jsonl(CHEMIN_CHUNKS_TABLES)

    # Charge le modèle BGE-M3 en exigeant un GPU
    modele = charger_modele_embeddings(exiger_gpu=True)

    # Transforme les chunks en vecteurs
    vecteurs = encoder_chunks(chunks, modele)

    # Sauvegarde les vecteurs et les chunks
    sauvegarder_embeddings(chunks, vecteurs)

    # Affiche le nombre de chunks et la dimension des vecteurs
    print("Chunks encodés :", len(chunks))
    print("Forme des embeddings :", vecteurs.shape)

    # Prépare une question pour tester la recherche par similarité
    question = "Comment charger un modèle pré-entraîné ?"

    # Encode la question et calcule sa similarité avec tous les chunks
    scores = vecteurs @ encoder_question(modele, question)[0]

    # Affiche les trois passages les plus proches de la question
    print("\nTrois passages les plus proches de la question :")

    for i in np.argsort(scores)[::-1][:3]:
        print(round(float(scores[i]), 3), "|", chunks[i]["doc_id"])


# ============================================================
# 7. EXÉCUTION DU MODULE
# ============================================================

# Lance main() uniquement si ce fichier est exécuté directement
if __name__ == "__main__":
    main()
