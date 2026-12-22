"""Pipeline complet : comprendre -> chercher -> reclasser -> confiance -> réponse ou escalade.

C'est le point d'entrée du projet : l'interface Streamlit, l'évaluation et la ligne de commande
appellent tous `repondre(M, question, ...)`. Aucune logique n'est dupliquée ailleurs.

Essayer en ligne de commande :  python -m src.rag.rag_pipeline "Comment charger un modèle ?"
"""
import sys
import time

from src.rag.confidence import (
    AVERTISSEMENT_ABSENTS, AVERTISSEMENT_MOYENNE, MESSAGE_ERREUR, MESSAGE_ESCALADE, MESSAGE_HORS_SUJET, creer_ticket, ecart_notes,
    journaliser_requete, niveau_confiance,
)
from src.rag.embeddings import charger_chunks_et_vecteurs, charger_modele_embeddings
from src.rag.llm import (
    choisir_passages, comprendre, construire_contexte, creer_client, elements_absents,
    generer_reponse, sources_citees,
)
from src.rag.config import K_FINAL
from src.rag.reranker import charger_cross_encoder, reranker
from src.rag.vector_store import charger_ou_construire_index, construire_bm25


RAPPEL_CITATION = ("\n\nIMPORTANT : cite chaque information avec le numéro de sa source, "
                   "par exemple [1] ou [2], à la fin de la phrase concernée.")
MARQUES_REFUS = ("je ne trouve pas", "ne précise pas", "ne contient pas", "pas d'information")


def est_refus(reponse):
    """Vrai si le LLM dit qu'il ne trouve pas l'information (donc rien à citer)."""
    return any(m in reponse.lower() for m in MARQUES_REFUS)


def charger_moteur():
    """Charge chunks, vecteurs, FAISS, BM25, modèle d'embeddings, reranker local et client LLM (une seule fois).
    Renvoie le dictionnaire `M` que reçoivent toutes les fonctions de recherche."""
    chunks, vecteurs = charger_chunks_et_vecteurs()
    return {
        "chunks": chunks,
        "index": charger_ou_construire_index(vecteurs),
        "bm25": construire_bm25(chunks),
        "encodeur": charger_modele_embeddings(),
        "client": creer_client(),
        "cross_encoder": charger_cross_encoder(),
    }


def repondre(M, question, historique=None, session=None, afficher=False, journaliser=True):
    """Renvoie un dictionnaire (réponse, sources, confiance, escalade...) et journalise la requête.
    historique : liste de {"role": "user" | "assistant", "content": "..."}
    journaliser=False : pour l'évaluation (ne pollue ni le journal ni les tickets)."""
    debut = time.time()
    r = {"question": question, "requete": None, "reponse": "", "sources": [],
         "passages": [], "note": None, "ecart": None, "elements_absents": [],
         "note_hors_sujet": None, "hors_sujet_corrige": False,
         "confiance": None, "escalade": False, "erreur": None}
    try:
        texte_hist = "\n".join(
            f"{'Utilisateur' if t['role'] == 'user' else 'Assistant'} : {t['content']}"
            for t in (historique or [])[-6:]
        )

        # 1) comprendre la question (fautes, suivi, question trop vague ou hors sujet)
        action, requete = comprendre(M, question, texte_hist)
        r["requete"] = requete
        passages = None
        if action == "HORS_SUJET":
            # Le LLM peut se tromper (une tâche d'IA jugée « hors sujet »). Vérification locale et gratuite :
            # si la documentation contient un passage assez proche de la question telle qu'elle est posée
            # (note au moins égale à SEUIL_BAS), c'est une vraie question sur le sujet.
            try:
                passages = reranker(M, question, k=K_FINAL)
                r["note_hors_sujet"] = float(passages[0][1])
                if niveau_confiance(r["note_hors_sujet"]) != "basse":
                    action, requete = "REQUETE", question
                    r["requete"], r["hors_sujet_corrige"] = question, True
            except Exception as erreur:
                print("Vérification du hors sujet impossible :", erreur)
                passages = None
        if action == "CLARIFIER":
            r["reponse"], r["confiance"] = requete, "clarification"
        elif action == "HORS_SUJET":
            # question sans rapport avec Transformers : ni réponse, ni clarification, ni escalade humaine
            r["reponse"], r["confiance"] = MESSAGE_HORS_SUJET, "hors_sujet"
        else:
            # 2) chercher puis reclasser (on réutilise le classement déjà fait pour la vérification)
            if passages is None:
                passages = reranker(M, requete, k=K_FINAL)
            notes = [n for _, n in passages]
            r["note"] = float(notes[0])
            r["ecart"] = ecart_notes(notes)
            r["passages"] = [{"chunk_id": M["chunks"][i]["chunk_id"], "doc_id": M["chunks"][i]["doc_id"],
                              "titre": M["chunks"][i]["titre"], "url": M["chunks"][i]["citation_url"],
                              "note": round(float(n), 2)} for i, n in passages]
            r["confiance"] = niveau_confiance(r["note"])

            if r["confiance"] == "basse":
                # 3) confiance trop faible : on ne répond pas, on propose un humain
                r["escalade"] = True
                r["reponse"] = MESSAGE_ESCALADE
                if journaliser:
                    creer_ticket(question, r["note"])
            else:
                # 4) rédiger la réponse, un numéro par page
                # seuls les passages proches de la meilleure note vont au LLM (réponse ciblée)
                utiles = choisir_passages(passages)
                blocs, pages = construire_contexte([M["chunks"][i] for i, _ in utiles])
                reponse = generer_reponse(M, question, requete, blocs)
                if not sources_citees(reponse) and not est_refus(reponse):
                    # vraie réponse mais sans numéro de source : une seule relance avec rappel
                    reponse = generer_reponse(M, question + RAPPEL_CITATION, requete, blocs)

                if not sources_citees(reponse) and len(utiles) < len(passages):
                    # contexte élargi : le LLM n'a rien pu citer avec les passages les plus proches, on lui donne les 5
                    utiles = passages
                    blocs, pages = construire_contexte([M["chunks"][i] for i, _ in utiles])
                    reponse = generer_reponse(M, question, requete, blocs)
                    if not sources_citees(reponse) and not est_refus(reponse):
                        reponse = generer_reponse(M, question + RAPPEL_CITATION, requete, blocs)

                if not sources_citees(reponse):
                    # refus du LLM ou réponse sans citation : rien de vérifiable
                    if r["hors_sujet_corrige"]:
                        r["reponse"], r["confiance"] = MESSAGE_HORS_SUJET, "hors_sujet"
                    else:
                        r["confiance"], r["escalade"] = "basse", True
                        r["reponse"] = MESSAGE_ESCALADE
                        if journaliser:
                            creer_ticket(question, r["note"], motif="réponse sans source")
                else:
                    # fidélité : un nom de code ou de paramètre absent des passages est signalé
                    absents = elements_absents(reponse, [M["chunks"][i]["texte"] for i, _ in utiles])
                    r["elements_absents"] = absents
                    if len(absents) >= 3 and r["confiance"] == "haute":
                        r["confiance"] = "moyenne"   # beaucoup d'éléments non sourcés : prudence
                    if absents:
                        reponse += AVERTISSEMENT_ABSENTS + ", ".join(f"`{e}`" for e in absents)
                    if r["confiance"] == "moyenne":
                        reponse = AVERTISSEMENT_MOYENNE + reponse
                    r["reponse"] = reponse
                    r["sources"] = [{"n": n, "doc_id": pages[n]["doc_id"], "titre": pages[n]["titre"],
                                     "url": pages[n]["citation_url"]}
                                    for n in sources_citees(reponse) if n in pages]
    except Exception as erreur:
        r["erreur"] = f"{type(erreur).__name__}: {erreur}"
        r["escalade"] = True
        r["reponse"] = MESSAGE_ERREUR
        if journaliser:
            creer_ticket(question, r["note"], motif="erreur technique")

    r["duree_s"] = round(time.time() - debut, 2)
    if journaliser:
        journaliser_requete(r, session)
    if afficher:
        afficher_resultat(r)
    return r


def afficher_resultat(r):
    """Affiche une réponse dans la console (notebook ou terminal)."""
    print(r["reponse"])
    if r["sources"]:
        print("\nSources :")
        for s in r["sources"]:
            print(f"[{s['n']}] {s['doc_id']} : {s['url']}")
    note = "" if r["note"] is None else f" (note {r['note']:.2f})"
    print(f"\n— Confiance : {r['confiance']}{note} | Escalade : {'oui' if r['escalade'] else 'non'}"
          f" | {r['duree_s']} s")


if __name__ == "__main__":
    question_cli = " ".join(sys.argv[1:]) or "Comment charger un modèle avec AutoModel ?"
    repondre(charger_moteur(), question_cli, afficher=True)
