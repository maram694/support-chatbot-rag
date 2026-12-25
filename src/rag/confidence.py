"""Confiance, escalade vers un humain, tickets et journal des requêtes."""


# Gestion des dates et des heures
from datetime import datetime

# Importation des chemins, seuils et fonctions de configuration
from src.rag.config import (
    CHEMIN_LOG, CHEMIN_TICKETS, FUSEAU, SEUIL_BAS, SEUIL_HAUT, ecrire_jsonl,
)


# ============================================================
# 1. MESSAGES UTILISÉS PAR LE CHATBOT
# ============================================================

# Message affiché lorsque la confiance est trop basse
MESSAGE_ESCALADE = ("Je ne suis pas sûr de pouvoir répondre avec la documentation. "
                    "Je vous propose de transmettre votre question à un expert humain.")

# Message affiché lorsque la question est hors sujet
MESSAGE_HORS_SUJET = ("Cette question ne concerne pas la documentation Hugging Face Transformers : "
                      "je ne peux pas y répondre. Posez-moi une question sur Transformers "
                      "(modèles, tokenizers, entraînement, génération, quantification...).")

# Message affiché en cas d'erreur technique
MESSAGE_ERREUR = "Une erreur technique est survenue. Votre question peut être transmise à un humain."

# Avertissement concernant les informations absentes des sources
AVERTISSEMENT_ABSENTS = "\n\n⚠️ Éléments absents des sources (à vérifier) : "

# Avertissement affiché lorsque la confiance est moyenne
AVERTISSEMENT_MOYENNE = "⚠️ Confiance moyenne : vérifiez ces informations dans les sources.\n\n"


# ============================================================
# 2. DÉTERMINATION DU NIVEAU DE CONFIANCE
# ============================================================

def niveau_confiance(note):

    # Confiance haute si la note dépasse le seuil supérieur
    if note >= SEUIL_HAUT:
        return "haute"

    # Confiance moyenne si la note atteint le seuil inférieur
    if note >= SEUIL_BAS:
        return "moyenne"

    # Confiance basse si la note est inférieure aux deux seuils
    return "basse"


# ============================================================
# 3. CALCUL DE L'ÉCART ENTRE LES NOTES
# ============================================================

def ecart_notes(notes):
    """Calcule l'écart entre la meilleure note et la moyenne des autres."""

    # Calcule l'écart s'il existe plusieurs notes
    if len(notes) > 1:
        return float(notes[0] - sum(notes[1:]) / len(notes[1:]))

    # Retourne zéro lorsqu'il n'y a qu'une seule note
    return 0.0


# ============================================================
# 4. GESTION DE LA DATE ET DE L'HEURE
# ============================================================

def maintenant():

    # Retourne la date et l'heure selon le fuseau configuré
    return datetime.now(FUSEAU)


# ============================================================
# 5. CRÉATION D'UN TICKET POUR UN EXPERT HUMAIN
# ============================================================

def creer_ticket(question, note, motif="confiance basse"):
    """Crée un ticket d'escalade pour un expert humain."""

    # Enregistre le ticket dans le fichier JSONL
    ecrire_jsonl(CHEMIN_TICKETS, {
        "date": maintenant().isoformat(timespec="seconds"),
        "question": question,
        "note": None if note is None else round(float(note), 2),
        "motif": motif,
        "statut": "à traiter",
    })


# ============================================================
# 6. ENREGISTREMENT DES REQUÊTES
# ============================================================

def journaliser_requete(r, session=None):
    """Enregistre une requête et son résultat dans le journal."""

    # Sauvegarde la date, la session et les informations de la requête
    ecrire_jsonl(CHEMIN_LOG, {
        "date": maintenant().isoformat(timespec="seconds"),
        "session": session,
        **r
    })
