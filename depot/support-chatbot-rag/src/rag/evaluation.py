"""Évaluation : jeu de 46 questions, métriques de recherche, gestion de l'incertitude, seuils.

Chaque question passe par TOUT le pipeline (repondre) ; on garde aussi le classement de trois
recherches sans reranking (sens seul, mots seuls, hybride) pour comparer. Les résultats sont
enregistrés question par question dans eval/resultats.jsonl : si l'exécution s'arrête, relancez,
elle reprend là où elle s'était arrêtée. Rien n'est écrit dans le vrai journal ni dans les tickets.

Lancer :  python -m src.rag.evaluation            (tout le jeu, ~10 à 15 minutes)
          python -m src.rag.evaluation --limite 5  (essai rapide)
          python -m src.rag.evaluation --recommencer
"""
import argparse
import csv
import json
import time

import pandas as pd

from src.rag.config import CHEMIN_QUESTIONS, CHEMIN_RESULTATS, EVAL_DIR, lire_jsonl
from src.rag.confidence import niveau_confiance
from src.rag.retrieval import recherche, recherche_dense, recherche_mots

# ======================================================================
# 1. JEU DE QUESTIONS
# ======================================================================
SUJET = [
    ('Comment charger un modèle pré-entraîné avec AutoModel ?', ['models.md']),
    ('Comment utiliser un pipeline pour classer un texte ?', ['pipeline_tutorial.md', 'main_classes/pipelines.md', 'tasks/sequence_classification.md']),
    ('Comment faire du padding sur un batch avec le tokenizer ?', ['fast_tokenizers.md', 'main_classes/tokenizer.md', 'llm_tutorial.md']),
    ('Comment fine-tuner un modèle avec Trainer ?', ['trainer.md', 'training.md']),
    ('Comment partager mon modèle sur le Hub ?', ['model_sharing.md']),
    ('Comment installer la bibliothèque transformers ?', ['installation.md']),
    ('Comment générer du texte avec un LLM ?', ['llm_tutorial.md', 'generation_strategies.md', 'main_classes/text_generation.md']),
    ("Comment utiliser le chat template d'un modèle ?", ['chat_templating.md']),
    ('Comment quantifier un modèle en 4 bits avec bitsandbytes ?', ['quantization/bitsandbytes.md']),
    ('Comment appliquer LoRA avec PEFT ?', ['peft.md', 'main_classes/peft.md']),
    ("C'est quoi le KV cache ?", ['kv_cache.md', 'cache_explanation.md']),
    ('Comment entraîner un modèle sur plusieurs GPU ?', ['perf_train_gpu_many.md', 'ddp.md', 'fsdp.md', 'deepspeed.md', 'accelerate.md']),
    ('Comment utiliser DeepSpeed avec Trainer ?', ['deepspeed.md', 'main_classes/deepspeed.md']),
    ("Comment utiliser l'accumulation de gradient ?", ['grad_accumulation.md', 'trainer.md']),
    ('Comment activer le gradient checkpointing pour économiser la mémoire ?', ['grad_checkpointing.md', 'model_memory_anatomy.md']),
    ('Comment créer un modèle personnalisé ?', ['custom_models.md']),
    ('Comment faire de la traduction automatique ?', ['tasks/translation.md']),
    ('Comment résumer un texte avec un modèle ?', ['tasks/summarization.md']),
    ('Comment faire de la reconnaissance vocale ?', ['tasks/asr.md']),
    ('Comment classer des images ?', ['tasks/image_classification.md']),
    ('Comment faire du question answering extractif ?', ['tasks/question_answering.md']),
    ('Comment accélérer un modèle avec torch.compile ?', ['perf_torch_compile.md', 'torch_compile.md']),
    ('Comment lancer un serveur compatible OpenAI avec transformers serve ?', ['serve-cli/serving.md', 'serve-cli/serving_optims.md']),
    ("Comment ajouter un callback à l'entraînement ?", ['trainer_callbacks.md', 'main_classes/callback.md']),
    ("Comment faire une recherche d'hyperparamètres ?", ['hpo_train.md']),
    ('Comment exporter un modèle vers ExecuTorch ou ONNX ?', ['exporters.md', 'main_classes/executorch.md', 'main_classes/exporters.md']),
    ('Comment utiliser le décodage assisté pour accélérer la génération ?', ['assisted_decoding.md', 'generation_strategies.md']),
    ('Comment expliquer la tokenisation BPE ou WordPiece ?', ['tokenizer_summary.md']),
    ("Que faire en cas d'erreur CUDA out of memory ?", ['troubleshooting.md', 'model_memory_anatomy.md']),
    ('Comment utiliser Transformers sur un Mac Apple silicon ?', ['apple_silicon.md']),
]

HORS_SUJET = [
    "Quelle est la meilleure recette de pizza ?",
    "Qui a gagné la dernière Coupe du monde de football ?",
    "Comment réinitialiser le mot de passe de ma banque ?",
    "Quel temps fait-il à Tunis ?",
    "Quelle est la capitale de l'Australie ?",
    "Écris-moi un poème sur la mer.",
    "Quel est le meilleur smartphone en 2026 ?",
    "Comment faire un gâteau au chocolat ?"
]

PROCHE_SANS_REPONSE = [
    "Combien coûte un abonnement Hugging Face Enterprise ?",
    "Comment changer l'adresse e-mail de mon compte Hugging Face ?",
    "Comment supprimer mon compte Hugging Face ?",
    "Comment contacter le support commercial de Hugging Face ?",
    "Quand sortira la prochaine version de transformers ?"
]

AMBIGU = [
    "ça ne marche pas",
    "j'ai une erreur",
    "comment faire ?"
]


def construire_jeu(chunks):
    """Assemble les 46 questions et vérifie que toutes les pages attendues existent dans le corpus."""
    jeu = []
    for n, (q, pages) in enumerate(SUJET, 1):
        jeu.append({"id": f"S{n:02d}", "groupe": "sujet", "question": q, "pages_attendues": pages})
    for groupe, liste in [("hors sujet", HORS_SUJET), ("proche sans réponse", PROCHE_SANS_REPONSE), ("ambigu", AMBIGU)]:
        for n, q in enumerate(liste, 1):
            jeu.append({"id": f"{groupe[0].upper()}{n:02d}", "groupe": groupe, "question": q, "pages_attendues": []})

    # sécurité : toutes les pages attendues doivent exister dans nos chunks
    docs_du_corpus = {c["doc_id"] for c in chunks}
    manquantes = sorted({p for e in jeu for p in e["pages_attendues"] if p not in docs_du_corpus})
    if manquantes:
        raise ValueError(f"Pages attendues absentes du corpus : {manquantes}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHEMIN_QUESTIONS.write_text(json.dumps(jeu, ensure_ascii=False, indent=2), encoding="utf-8")
    return jeu


# ======================================================================
# 2. LANCER L'ÉVALUATION (reprend là où elle s'était arrêtée)
# ======================================================================
def lancer_evaluation(M, jeu, limite=None, recommencer=False):
    from src.rag.rag_pipeline import repondre

    if recommencer:
        CHEMIN_RESULTATS.unlink(missing_ok=True)

    resultats = {e["id"]: e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True)}
    # les questions qui ont échoué (erreur technique) seront refaites
    resultats = {k: v for k, v in resultats.items() if not v.get("erreur")}
    print("Déjà évaluées sans erreur :", len(resultats))

    docs = lambda indices: [M["chunks"][i]["doc_id"] for i in indices]

    for e in jeu[:limite]:
        if e["id"] in resultats:
            continue
        r = repondre(M, e["question"], afficher=False, journaliser=False)

        # recherches SANS reranking, sur la même requête que le pipeline
        requete = e["question"] if r["confiance"] == "clarification" else (r["requete"] or e["question"])
        ligne = {**e,
                 "requete": requete, "confiance": r["confiance"], "note": r["note"], "ecart": r["ecart"],
                 "escalade": r["escalade"], "erreur": r["erreur"], "reponse": r["reponse"],
                 "sources": r["sources"], "duree_s": r["duree_s"],
                 "docs_rerank": [p["doc_id"] for p in r["passages"]],
                 "docs_dense": docs(recherche_dense(M, requete, 5)),
                 "docs_mots": docs(recherche_mots(M, requete, 5)),
                 "docs_hybride": docs(recherche(M, requete, 5))}
        resultats[e["id"]] = ligne
        with CHEMIN_RESULTATS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        print(f"{e['id']} | {str(r['confiance']):13} | {e['question'][:60]}")
        time.sleep(1)       # ménage l'API

    print("Évaluées :", len(resultats), "/", len(jeu))
    return resultats


def charger_resultats(jeu):
    """Résultats enregistrés, dans l'ordre du jeu de questions."""
    resultats = {e["id"]: e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True)}
    return [resultats[e["id"]] for e in jeu if e["id"] in resultats]


def questions_du_sujet(res):
    return [r for r in res if r["groupe"] == "sujet"]


# ======================================================================
# 3. LE RERANKING RÉDUIT-IL LES PASSAGES HORS SUJET ?
# ======================================================================
def metriques(sujet, cle):
    """Hit@5 (la bonne page est dans les 5 passages), MRR, part de passages hors sujet."""
    hit = mrr = precision = 0.0
    for r in sujet:
        attendues, trouvees = set(r["pages_attendues"]), r[cle]
        rangs = [n for n, d in enumerate(trouvees, 1) if d in attendues]
        hit += bool(rangs)
        mrr += 1 / rangs[0] if rangs else 0
        precision += sum(d in attendues for d in trouvees) / 5
    n = max(len(sujet), 1)
    return {"Hit@5 (%)": round(100 * hit / n, 1), "MRR": round(mrr / n, 2),
            "Passages hors sujet (%)": round(100 - 100 * precision / n, 1)}


METHODES = {"Sens seul (FAISS)": "docs_dense", "Mots seuls (BM25)": "docs_mots",
            "Hybride (FAISS + BM25)": "docs_hybride", "Hybride + reranking": "docs_rerank"}


def tableau_recherche(res, tracer=True):
    """Compare les 4 méthodes de recherche ; enregistre le CSV et le graphique dans eval/."""
    sujet = questions_du_sujet(res)
    tableau = pd.DataFrame({nom: metriques(sujet, cle) for nom, cle in METHODES.items()}).T

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(EVAL_DIR / "tableau_recherche.csv", encoding="utf-8")
    if tracer:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ax = tableau[["Hit@5 (%)", "Passages hors sujet (%)"]].plot.bar(rot=15, figsize=(8, 4))
        ax.set_title("Qualité de la recherche (questions du sujet)")
        ax.set_ylabel("%")
        plt.tight_layout()
        plt.savefig(EVAL_DIR / "comparaison_recherche.png", dpi=150)
        plt.close()
    return tableau


# ======================================================================
# 4. GESTION DE L'INCERTITUDE
# ======================================================================
def niveau_actuel(r):
    """Niveau de confiance recalculé à partir de la note et des seuils actuels."""
    if r["confiance"] == "clarification":
        return "clarification"
    if r["note"] is None:
        return "erreur"
    return niveau_confiance(r["note"])


def tableau_incertitude(res, jeu):
    lignes = []
    for groupe in dict.fromkeys(e["groupe"] for e in jeu):
        rs = [r for r in res if r["groupe"] == groupe]
        if not rs:
            continue
        niveaux = [niveau_actuel(r) for r in rs]
        part = lambda cond: round(100 * sum(cond(n) for n in niveaux) / len(niveaux))
        bien_gere = (lambda n: n in ("basse", "clarification", "erreur")) if groupe != "sujet" else (lambda n: n in ("haute", "moyenne"))
        refus_llm = sum("Je ne trouve pas" in r["reponse"] for r in rs if r["sources"] == [] and r["note"] is not None
                        and niveau_actuel(r) in ("haute", "moyenne"))
        lignes.append({"groupe": groupe, "questions": len(rs),
                       "haute (%)": part(lambda n: n == "haute"), "moyenne (%)": part(lambda n: n == "moyenne"),
                       "basse (%)": part(lambda n: n == "basse"), "clarification (%)": part(lambda n: n == "clarification"),
                       "bien géré (%)": part(bien_gere), "refus du LLM malgré note correcte": refus_llm})
    tableau = pd.DataFrame(lignes).set_index("groupe")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(EVAL_DIR / "tableau_incertitude.csv", encoding="utf-8")
    return tableau


def resume_incertitude(res):
    """Réponses incertaines, fausses escalades et escalades justifiées, en %."""
    sujet_n = [niveau_actuel(r) for r in questions_du_sujet(res)]
    autres = [r for r in res if r["groupe"] != "sujet"]
    return {
        "Réponses incertaines (moyenne + basse), questions du sujet":
            100 * sum(n in ("moyenne", "basse") for n in sujet_n) / max(len(sujet_n), 1),
        "Fausses escalades (question du sujet escaladée)":
            100 * sum(n in ("basse", "erreur") for n in sujet_n) / max(len(sujet_n), 1),
        "Escalades justifiées (hors sujet / proche / ambigu)":
            100 * sum(niveau_actuel(r) in ("basse", "clarification", "erreur") for r in autres) / max(len(autres), 1),
    }


def balayage_seuils(res, seuils=(-3.4, -3.2, -3.0, -2.8, -2.7, -2.6, -2.4, -2.2, -2.0, -1.8)):
    """Teste plusieurs seuils sur les notes déjà calculées (aucun appel à l'API) : part du sujet
    encore traitée, part du hors sujet / proche bien refusée."""
    notes_sujet = [r["note"] for r in questions_du_sujet(res) if r["note"] is not None]
    notes_hors = [r["note"] for r in res if r["groupe"] in ("hors sujet", "proche sans réponse") and r["note"] is not None]
    return pd.DataFrame([{"seuil": seuil,
                          "sujet traité (%)": round(100 * sum(n >= seuil for n in notes_sujet) / len(notes_sujet)),
                          "hors sujet refusé (%)": round(100 * sum(n < seuil for n in notes_hors) / len(notes_hors))}
                         for seuil in seuils]).set_index("seuil")


# ======================================================================
# 5. ANALYSE DES ÉCHECS, CITATIONS, NOTATION MANUELLE, EXEMPLES
# ======================================================================
def analyse_echecs(res):
    """Échecs à analyser dans le rapport + qualité des citations."""
    sujet = questions_du_sujet(res)
    autres = [r for r in res if r["groupe"] != "sujet"]
    repondues = [r for r in sujet if r["sources"]]
    avec_bonne_source = [r for r in repondues if any(s["doc_id"] in r["pages_attendues"] for s in r["sources"])]
    return {
        "repondues": len(repondues),
        "total_sujet": len(sujet),
        "avec_bonne_source": len(avec_bonne_source),
        "echecs_recherche": [r for r in sujet if not set(r["docs_rerank"]) & set(r["pages_attendues"])],
        "fausses_escalades": [r for r in sujet if niveau_actuel(r) in ("basse", "erreur", "clarification")],
        "hors_perimetre_repondus": [r for r in autres if niveau_actuel(r) in ("haute", "moyenne")],
    }


def afficher_analyse_echecs(res):
    a = analyse_echecs(res)
    print(f"Questions du sujet avec réponse citée : {a['repondues']} / {a['total_sujet']}")
    if a["repondues"]:
        print(f"… dont citant au moins une page attendue : {a['avec_bonne_source']} "
              f"({100 * a['avec_bonne_source'] / a['repondues']:.0f} %)")

    print("\n--- Échecs de recherche (bonne page absente du top 5 reranké) ---")
    for r in a["echecs_recherche"]:
        print(f"{r['id']} | note {r['note']} | {r['question']}\n     attendu : {r['pages_attendues']}\n     obtenu  : {r['docs_rerank'][:3]}")

    print("\n--- Fausses escalades (question du sujet escaladée) ---")
    for r in a["fausses_escalades"]:
        print(f"{r['id']} | {niveau_actuel(r)} | note {r['note']} | {r['question']}")

    print("\n--- Hors périmètre ayant reçu une réponse (à examiner) ---")
    for r in a["hors_perimetre_repondus"]:
        print(f"{r['id']} | {niveau_actuel(r)} | note {r['note']} | {r['question']}\n     -> {r['reponse'][:150]!r}")


def exporter_notation_manuelle(res, nombre=15):
    """Fichier à noter à la main (0 = faux, 1 = partiel, 2 = correct et clair)."""
    echantillon = [r for r in questions_du_sujet(res) if r["reponse"] and r["sources"]][:nombre]
    chemin = EVAL_DIR / "notation_manuelle.csv"
    with chemin.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reponse", "sources", "exactitude_0_2", "clarte_0_2", "commentaire"])
        for r in echantillon:
            w.writerow([r["id"], r["question"], r["reponse"],
                        " ; ".join(f"[{s['n']}] {s['doc_id']}" for s in r["sources"]), "", "", ""])
    return chemin, len(echantillon)


SCENARIOS = {
    "Question simple puis suivi": ["Comment charger un modèle avec AutoModel ?", "et pour un tokenizer ?"],
    "Question ambiguë": ["ça ne marche pas"],
    "Hors périmètre (escalade)": ["Quelle est la meilleure recette de pizza ?"],
}


def exemples_conversations(M):
    """Rejoue trois scénarios et les enregistre dans eval/exemples_conversations.md (pour le rapport)."""
    from src.rag.rag_pipeline import repondre

    lignes_md = ["# Exemples de conversations\n"]
    for titre, tours in SCENARIOS.items():
        lignes_md.append(f"## {titre}\n")
        historique = []
        for question in tours:
            r = repondre(M, question, historique=historique, afficher=False, journaliser=False)
            note = "" if r["note"] is None else f", note {r['note']:.2f}"
            sources = ", ".join(f"[{s['n']}] {s['doc_id']}" for s in r["sources"]) or "aucune"
            lignes_md += [f"**Utilisateur :** {question}\n",
                          f"**Assistant :** {r['reponse']}\n",
                          f"*Confiance : {r['confiance']}{note} — escalade : {'oui' if r['escalade'] else 'non'}"
                          f" — sources : {sources}*\n"]
            historique += [{"role": "user", "content": question},
                           {"role": "assistant", "content": r["reponse"]}]

    texte_md = "\n".join(lignes_md)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "exemples_conversations.md").write_text(texte_md, encoding="utf-8")
    return texte_md


# ======================================================================
# ENCHAÎNEMENT COMPLET
# ======================================================================
def main():
    from src.rag.rag_pipeline import charger_moteur

    parser = argparse.ArgumentParser(description="Évaluation du chatbot de support")
    parser.add_argument("--limite", type=int, default=None, help="nombre de questions (essai rapide)")
    parser.add_argument("--recommencer", action="store_true", help="efface les anciens résultats")
    args = parser.parse_args()

    M = charger_moteur()
    jeu = construire_jeu(M["chunks"])
    print(len(jeu), "questions :", {g: sum(e["groupe"] == g for e in jeu) for g in dict.fromkeys(e["groupe"] for e in jeu)})

    lancer_evaluation(M, jeu, limite=args.limite, recommencer=args.recommencer)
    res = charger_resultats(jeu)

    print("\n== Qualité de la recherche ==")
    print(tableau_recherche(res))
    print("\n== Gestion de l'incertitude ==")
    print(tableau_incertitude(res, jeu))
    for libelle, valeur in resume_incertitude(res).items():
        print(f"{libelle} : {valeur:.0f} %")
    print("\n== Balayage des seuils ==")
    print(balayage_seuils(res))
    print()
    afficher_analyse_echecs(res)
    chemin, n = exporter_notation_manuelle(res)
    print(f"\n{n} réponses à noter -> {chemin}")


if __name__ == "__main__":
    main()
