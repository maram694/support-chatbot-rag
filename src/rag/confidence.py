"""Confiance, escalade vers un humain, tickets et journal des requêtes.

Trois niveaux, à partir de la MEILLEURE note du reranker (seuils dans config.py) :
  haute    note >= SEUIL_HAUT            réponse normale avec sources
  moyenne  SEUIL_BAS <= note < SEUIL_HAUT  réponse avec avertissement « vérifiez les sources »
  basse    note < SEUIL_BAS              pas de réponse : escalade (ticket pour un expert humain)
"""
from datetime import datetime

from src.rag.config import (
    CHEMIN_LOG, CHEMIN_TICKETS, FUSEAU, SEUIL_BAS, SEUIL_HAUT, ecrire_jsonl,
)

MESSAGE_ESCALADE = ("Je ne suis pas sûr de pouvoir répondre avec la documentation. "
                    "Je vous propose de transmettre votre question à un expert humain.")
MESSAGE_HORS_SUJET = ("Cette question ne concerne pas la documentation Hugging Face Transformers : "
                      "je ne peux pas y répondre. Posez-moi une question sur Transformers "
                      "(modèles, tokenizers, entraînement, génération, quantification...).")
MESSAGE_ERREUR = "Une erreur technique est survenue. Votre question peut être transmise à un humain."
AVERTISSEMENT_ABSENTS = "\n\n⚠️ Éléments absents des sources (à vérifier) : "
AVERTISSEMENT_MOYENNE = "⚠️ Confiance moyenne : vérifiez ces informations dans les sources.\n\n"


def niveau_confiance(note):
    if note >= SEUIL_HAUT:
        return "haute"
    if note >= SEUIL_BAS:
        return "moyenne"
    return "basse"


def ecart_notes(notes):
    """Écart entre la meilleure note et la moyenne des suivantes (0 s'il n'y en a qu'une)."""
    if len(notes) > 1:
        return float(notes[0] - sum(notes[1:]) / len(notes[1:]))
    return 0.0


def maintenant():
    return datetime.now(FUSEAU)


def creer_ticket(question, note, motif="confiance basse"):
    """Ouvre un ticket « à traiter » pour un expert humain."""
    ecrire_jsonl(CHEMIN_TICKETS, {
        "date": maintenant().isoformat(timespec="seconds"),
        "question": question,
        "note": None if note is None else round(float(note), 2),
        "motif": motif,
        "statut": "à traiter",
    })


def journaliser_requete(r, session=None):
    """Enregistre une requête et son résultat dans logs/requetes.jsonl."""
    ecrire_jsonl(CHEMIN_LOG, {"date": maintenant().isoformat(timespec="seconds"),
                              "session": session, **r})
