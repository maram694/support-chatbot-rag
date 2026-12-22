"""Reclassement des passages candidats avec un reranker local (cross-encoder).

La recherche hybride (FAISS + BM25) renvoie 30 candidats. Le reranker lit la question avec chaque
candidat et donne une note de pertinence ; on garde les 5 meilleurs. Modèle : Qwen/Qwen3-Reranker-0.6B
(modèle de langue utilisé comme cross-encoder), exécuté sur le GPU de la machine (aucune API : pas de
clé, pas de quota, pas de panne).

La note est la différence de logits « oui - non » du modèle : elle sert à classer les passages et à
estimer la confiance, ce n'est pas un pourcentage (des valeurs négatives sont normales). Son échelle
dépend du modèle : les seuils de confiance de config.py sont calibrés pour Qwen.
"""
from src.rag.config import CACHE_MODELES, CONFIG, K_CANDIDATS, K_FINAL
from src.rag.retrieval import recherche


def charger_cross_encoder():
    """Charge le reranker (GPU si disponible). À faire une seule fois."""
    import torch
    from sentence_transformers import CrossEncoder

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    CACHE_MODELES.mkdir(parents=True, exist_ok=True)
    return CrossEncoder(
        CONFIG["rerank_model"],
        device=appareil,
        max_length=512,
        cache_folder=str(CACHE_MODELES),
        prompts={
            "support": (
                "Given a question about Hugging Face Transformers, "
                "rank documentation passages by how directly they answer it."
            )
        },
        default_prompt_name="support",
    )


def reranker(M, question, k=K_FINAL):
    """Recherche hybride (30 candidats), puis reranking : renvoie les k meilleurs (numéro de chunk, note).
    Les notes sont les différences de logits brutes (pas de sigmoïde)."""
    import torch

    if M.get("cross_encoder") is None:
        M["cross_encoder"] = charger_cross_encoder()
    candidats = recherche(M, question, k=K_CANDIDATS)
    if not candidats:
        raise RuntimeError("Aucun passage candidat pour cette question")
    notes = M["cross_encoder"].predict(
        [(question, M["chunks"][i]["texte"]) for i in candidats],
        batch_size=16, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    classes = sorted(zip(candidats, notes), key=lambda x: x[1], reverse=True)[:k]
    return [(int(i), float(n)) for i, n in classes]
