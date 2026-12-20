"""Reclassement des passages candidats avec le reranker NVIDIA (cross-encoder).

La note renvoyée est un logit : elle sert à classer les passages, ce n'est pas
un pourcentage de confiance (des valeurs négatives sont normales).
"""
import os
import time

import requests

from src.rag.config import CONFIG, K_CANDIDATS, K_FINAL, cle_nvidia
from src.rag.retrieval import recherche


def url_rerank():
    return f"https://ai.api.nvidia.com/v1/retrieval/{CONFIG['rerank_model']}/reranking"


def envoyer_rerank(M, question, indices):
    """Envoie une demande au reranker, avec nouvel essai si l'API est occupée."""
    corps = {
        "model": CONFIG["rerank_model"],
        "query": {"text": question},
        # le reranker refuse les balises <img, même dans du code
        "passages": [{"text": M["chunks"][i]["texte"].replace("<img", "< img")} for i in indices],
        "truncate": "END",
    }
    cle_nvidia()
    entetes = {"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}",
               "Accept": "application/json"}
    for essai in range(3):
        reponse = requests.post(url_rerank(), headers=entetes, json=corps, timeout=60)
        if reponse.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(10 * (essai + 1))
    return reponse


def reranker(M, question, k=K_FINAL):
    """Recherche hybride (30 candidats), puis reranking : renvoie les k meilleurs (chunk, note)."""
    candidats = recherche(M, question, k=K_CANDIDATS)
    notes = {}            # numéro du chunk -> note
    refuses = []          # passages refusés par le filtre de sécurité de NVIDIA

    def noter(indices):
        reponse = envoyer_rerank(M, question, indices)
        if reponse.status_code == 422:        # filtre de sécurité : un passage est refusé
            if len(indices) == 1:
                refuses.append(indices[0])    # on ignore ce passage
                return
            milieu = len(indices) // 2        # on coupe en deux pour isoler le passage refusé
            noter(indices[:milieu])
            noter(indices[milieu:])
            return
        if reponse.status_code != 200:
            print("Erreur reranker :", reponse.status_code, reponse.text[:300])
            reponse.raise_for_status()
        for r in reponse.json()["rankings"]:
            notes[indices[r["index"]]] = r["logit"]

    noter(candidats)
    if refuses:
        print(f"(reranker : {len(refuses)} passage(s) refusé(s) par le filtre de NVIDIA, ignoré(s))")
    if not notes:
        raise RuntimeError("Reranker : tous les passages ont été refusés")

    # trier par note et garder les k meilleurs
    return sorted(notes.items(), key=lambda x: x[1], reverse=True)[:k]
