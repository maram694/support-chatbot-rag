"""Évaluation : jeu de 46 questions, métriques de recherche, gestion de l'incertitude, seuils.

Chaque question passe par TOUT le pipeline (repondre) ; on garde aussi le classement de trois
recherches sans reranking (sens seul, mots seuls, hybride) pour comparer. Les résultats sont
enregistrés question par question dans eval/resultats.jsonl : si l'exécution s'arrête, relancez,
elle reprend là où elle s'était arrêtée. Rien n'est écrit dans le vrai journal ni dans les tickets.

Lancer :  python -m src.rag.evaluation            (tout le jeu, ~10 à 15 minutes)
          python -m src.rag.evaluation --limite 5  (essai rapide)
          python -m src.rag.evaluation --recommencer
"""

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

# Configuration, seuils, chemins et lecture des fichiers JSONL
from src.rag.config import CHEMIN_QUESTIONS, CHEMIN_RESULTATS, EVAL_DIR, SEUIL_BAS, SEUIL_HAUT, lire_jsonl
from src.rag.confidence import niveau_confiance
from src.rag.retrieval import recherche, recherche_dense, recherche_mots


# ======================================================================
# 1. JEU DE QUESTIONS
# ======================================================================
# Questions dont les réponses sont censées se trouver dans la documentation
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

# Questions sans rapport avec la documentation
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

# Questions liées à Hugging Face, mais dont les réponses ne sont pas documentées
PROCHE_SANS_REPONSE = [
    "Combien coûte un abonnement Hugging Face Enterprise ?",
    "Comment changer l'adresse e-mail de mon compte Hugging Face ?",
    "Comment supprimer mon compte Hugging Face ?",
    "Comment contacter le support commercial de Hugging Face ?",
    "Quand sortira la prochaine version de transformers ?"
]

# Questions trop vagues pour permettre une réponse précise
AMBIGU = [
    "ça ne marche pas",
    "j'ai une erreur",
    "comment faire ?"
]


def construire_jeu(chunks):
    """Assemble les 46 questions et vérifie que toutes les pages attendues existent dans le corpus."""
    jeu = []

    # Ajoute les questions du sujet avec un identifiant et leurs pages de référence
    for n, (q, pages) in enumerate(SUJET, 1):
        jeu.append({"id": f"S{n:02d}", "groupe": "sujet", "question": q, "pages_attendues": pages})

    # Ajoute les autres groupes, sans page attendue
    for groupe, liste in [("hors sujet", HORS_SUJET), ("proche sans réponse", PROCHE_SANS_REPONSE), ("ambigu", AMBIGU)]:
        for n, q in enumerate(liste, 1):
            jeu.append({"id": f"{groupe[0].upper()}{n:02d}", "groupe": groupe, "question": q, "pages_attendues": []})

    # Vérifie que toutes les pages de référence existent dans le corpus
    docs_du_corpus = {c["doc_id"] for c in chunks}
    manquantes = sorted({p for e in jeu for p in e["pages_attendues"] if p not in docs_du_corpus})
    if manquantes:
        raise ValueError(f"Pages attendues absentes du corpus : {manquantes}")

    # Crée le dossier d'évaluation et sauvegarde le jeu de questions
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHEMIN_QUESTIONS.write_text(json.dumps(jeu, ensure_ascii=False, indent=2), encoding="utf-8")
    return jeu


# ======================================================================
# 2. LANCER L'ÉVALUATION (reprend là où elle s'était arrêtée)
# ======================================================================
def lancer_evaluation(M, jeu, limite=None, recommencer=False):
    # Importe le pipeline ici pour éviter un import inutile au chargement du module
    from src.rag.rag_pipeline import repondre

    # Supprime les anciens résultats si l'utilisateur demande une nouvelle évaluation
    if recommencer:
        CHEMIN_RESULTATS.unlink(missing_ok=True)

    # Recharge les résultats déjà enregistrés pour éviter de refaire les questions terminées
    resultats = {e["id"]: e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True)}
    # Les questions qui ont échoué techniquement seront exécutées à nouveau
    resultats = {k: v for k, v in resultats.items() if not v.get("erreur")}
    print("Déjà évaluées sans erreur :", len(resultats))

    # Convertit les indices des passages en identifiants de documents
    docs = lambda indices: [M["chunks"][i]["doc_id"] for i in indices]

    # Parcourt les questions, en respectant éventuellement la limite demandée
    for e in jeu[:limite]:
        if e["id"] in resultats:
            continue

        # Exécute le pipeline complet sans affichage ni journalisation réelle
        r = repondre(M, e["question"], afficher=False, journaliser=False)

        # Effectue trois recherches indépendantes sans reranking
        # Utilise la requête originale si le pipeline a demandé une clarification ou détecté du hors sujet
        requete = e["question"] if r["confiance"] in ("clarification", "hors_sujet") else (r["requete"] or e["question"])
        ligne = {**e,
                 "requete": requete, "confiance": r["confiance"], "note": r["note"], "ecart": r["ecart"],
                 "escalade": r["escalade"], "erreur": r["erreur"], "reponse": r["reponse"],
                 "sources": r["sources"], "duree_s": r["duree_s"],
                 "elements_absents": r["elements_absents"], "note_hors_sujet": r["note_hors_sujet"],
                 "hors_sujet_corrige": r["hors_sujet_corrige"],
                 "docs_rerank": [p["doc_id"] for p in r["passages"]],
                 "docs_dense": docs(recherche_dense(M, requete, 5)),
                 "docs_mots": docs(recherche_mots(M, requete, 5)),
                 "docs_hybride": docs(recherche(M, requete, 5))}
        resultats[e["id"]] = ligne

        # Enregistre immédiatement chaque résultat pour permettre une reprise
        with CHEMIN_RESULTATS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")

        print(f"{e['id']} | {str(r['confiance']):13} | {e['question'][:60]}")
        time.sleep(1)       # ménage l'API

    print("Évaluées :", len(resultats), "/", len(jeu))
    return resultats


def charger_resultats(jeu):
    """Résultats enregistrés, dans l'ordre du jeu de questions."""
    # Recharge les résultats et respecte l'ordre initial des questions
    resultats = {e["id"]: e for e in lire_jsonl(CHEMIN_RESULTATS, tolerant=True)}
    return [resultats[e["id"]] for e in jeu if e["id"] in resultats]


def questions_du_sujet(res):
    # Ne conserve que les questions dont la réponse est censée être dans la documentation
    return [r for r in res if r["groupe"] == "sujet"]


# ======================================================================
# 3. LE RERANKING RÉDUIT-IL LES PASSAGES HORS SUJET ?
# ======================================================================
def metriques(sujet, cle):
    """Hit@5 (la bonne page est dans les 5 passages), MRR, part de passages hors sujet."""
    hit = mrr = precision = 0.0
    for r in sujet:
        attendues, trouvees = set(r["pages_attendues"]), r[cle]

        # Repère les positions des documents attendus dans les résultats
        rangs = [n for n, d in enumerate(trouvees, 1) if d in attendues]

        # Hit@5 : indique si au moins une bonne page apparaît dans les résultats
        hit += bool(rangs)

        # MRR : donne plus de poids aux bonnes pages classées en haut
        mrr += 1 / rangs[0] if rangs else 0

        # Mesure la proportion de documents attendus parmi les cinq résultats
        precision += sum(d in attendues for d in trouvees) / 5

    n = max(len(sujet), 1)
    return {"Hit@5 (%)": round(100 * hit / n, 1), "MRR": round(mrr / n, 2),
            "Passages hors sujet (%)": round(100 - 100 * precision / n, 1)}


# Associe chaque méthode de recherche à la clé contenant ses résultats
METHODES = {"Sens seul (FAISS)": "docs_dense", "Mots seuls (BM25)": "docs_mots",
            "Hybride (FAISS + BM25)": "docs_hybride", "Hybride + reranking": "docs_rerank"}


def tableau_recherche(res, tracer=True):
    """Compare les 4 méthodes de recherche ; enregistre le CSV et le graphique dans eval/."""
    sujet = questions_du_sujet(res)

    # Calcule les métriques pour chaque méthode et construit un tableau comparatif
    tableau = pd.DataFrame({nom: metriques(sujet, cle) for nom, cle in METHODES.items()}).T

    # Enregistre les résultats au format CSV
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(EVAL_DIR / "tableau_recherche.csv", encoding="utf-8")

    # Génère un graphique comparant le Hit@5 et les passages hors sujet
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
    """Ce que le chatbot a réellement fait pour cette question (et non ce que la note seule laisserait
    prévoir) : le pipeline peut escalader malgré une bonne note (refus du LLM, réponse sans source).
    Après un changement des seuils, relancez l'évaluation avec recommencer=True."""
    # Une erreur technique est distinguée des niveaux de confiance habituels
    if r.get("erreur"):
        return "erreur"
    return r["confiance"]


# Comportement attendu pour chaque groupe de questions (niveaux acceptés)
ATTENDU = {
    "sujet": ("haute", "moyenne"),                 # une réponse citée
    "hors sujet": ("hors_sujet",),                 # refus net : ni clarification, ni escalade humaine
    "proche sans réponse": ("basse", "erreur"),    # question sur HF absente de la doc : escalade humaine
    "ambigu": ("clarification",),                  # question trop vague : demande de précision
}


def bien_gere(r):
    """La question a-t-elle reçu le traitement attendu pour son groupe ?"""
    # Compare le résultat réel aux niveaux de confiance acceptés pour son groupe
    return niveau_actuel(r) in ATTENDU[r["groupe"]]


def tableau_incertitude(res, jeu):
    lignes = []
    # Calcule les statistiques séparément pour chaque groupe de questions
    for groupe in dict.fromkeys(e["groupe"] for e in jeu):
        rs = [r for r in res if r["groupe"] == groupe]
        if not rs:
            continue

        niveaux = [niveau_actuel(r) for r in rs]

        # Calcule le pourcentage correspondant à un niveau donné
        part = lambda cond: round(100 * sum(cond(n) for n in niveaux) / len(niveaux))

        # Compte les escalades malgré une note qui aurait dû permettre une meilleure confiance
        refus_llm = sum(r["confiance"] == "basse" and r["note"] is not None
                        and niveau_confiance(r["note"]) != "basse" for r in rs)

        lignes.append({"groupe": groupe, "questions": len(rs),
                       "haute (%)": part(lambda n: n == "haute"), "moyenne (%)": part(lambda n: n == "moyenne"),
                       "basse (%)": part(lambda n: n == "basse"), "clarification (%)": part(lambda n: n == "clarification"),
                       "hors sujet (%)": part(lambda n: n == "hors_sujet"),
                       "bien géré (%)": round(100 * sum(bien_gere(r) for r in rs) / len(rs)), "refus du LLM malgré note correcte": refus_llm})

    # Crée et exporte le tableau des niveaux de confiance par groupe
    tableau = pd.DataFrame(lignes).set_index("groupe")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(EVAL_DIR / "tableau_incertitude.csv", encoding="utf-8")
    return tableau


def resume_incertitude(res):
    """Réponses incertaines, fausses escalades et escalades justifiées, en %."""
    # Récupère les niveaux de confiance des questions du sujet
    sujet_n = [niveau_actuel(r) for r in questions_du_sujet(res)]
    autres = [r for r in res if r["groupe"] != "sujet"]
    return {
        "Réponses incertaines (moyenne + basse), questions du sujet":
            100 * sum(n in ("moyenne", "basse") for n in sujet_n) / max(len(sujet_n), 1),
        "Fausses escalades (question du sujet escaladée)":
            100 * sum(n in ("basse", "erreur") for n in sujet_n) / max(len(sujet_n), 1),
        "Questions hors du sujet bien traitées (refus net / escalade / précision selon le groupe)":
            100 * sum(bien_gere(r) for r in autres) / max(len(autres), 1),
    }


# Liste des seuils à tester pendant la calibration
GRILLE_SEUILS = (-4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def balayage_seuils(res, seuils=None):
    """Teste plusieurs seuils sur les notes déjà calculées (aucun appel à l'API) : part du sujet
    encore traitée, part du hors sujet / proche bien refusée."""
    seuils = seuils or GRILLE_SEUILS

    # Récupère les notes des questions du sujet
    notes_sujet = [r["note"] for r in questions_du_sujet(res) if r["note"] is not None]

    # Récupère les notes des questions hors sujet ou proches sans réponse
    notes_hors = [r["note"] for r in res if r["groupe"] in ("hors sujet", "proche sans réponse") and r["note"] is not None]

    # Simule l'effet de chaque seuil sur les deux catégories
    return pd.DataFrame([{"seuil": seuil,
                          "sujet traité (%)": round(100 * sum(n >= seuil for n in notes_sujet) / len(notes_sujet)),
                          "hors sujet refusé (%)": round(100 * sum(n < seuil for n in notes_hors) / len(notes_hors))}
                         for seuil in seuils]).set_index("seuil")


def calibrer_seuils(M, res):
    """Mesure, SANS appeler le LLM, la meilleure note du reranker pour chaque question posée telle quelle
    (en français). Les questions hors sujet n'ont aucune note dans l'évaluation (le LLM les refuse avant la
    recherche) : cette mesure comble le manque et permet de placer les seuils entre les deux groupes.
    Renvoie (détail par question, résumé avec seuils proposés)."""
    from src.rag.reranker import reranker

    lignes = []
    # Calcule la meilleure note du reranker pour chaque question originale
    for r in res:
        brute = float(reranker(M, r["question"], k=1)[0][1])
        lignes.append({"id": r["id"], "groupe": r["groupe"], "question": r["question"][:55],
                       "note pipeline": r["note"], "note question brute": round(brute, 2)})

    detail = pd.DataFrame(lignes)
    resume = {}

    # Sépare les notes des questions documentées et des autres questions
    sujet = [r["note"] for r in res if r["groupe"] == "sujet" and r["note"] is not None]
    autres = [x["note question brute"] for x in lignes if x["groupe"] in ("hors sujet", "proche sans réponse")]
    autres += [r["note"] for r in res if r["groupe"] in ("hors sujet", "proche sans réponse") and r["note"] is not None]

    if sujet and autres:
        # Recherche la note la plus faible du sujet et la plus forte des autres groupes
        plus_bas_sujet, plus_haut_autre = min(sujet), max(autres)
        resume = {"note la plus basse (sujet)": round(plus_bas_sujet, 2),
                  "note la plus haute (hors sujet / proche)": round(plus_haut_autre, 2)}

        # Si les deux groupes sont séparés, propose deux seuils intermédiaires
        if plus_bas_sujet > plus_haut_autre:
            tiers = (plus_bas_sujet - plus_haut_autre) / 3
            resume["SEUIL_BAS proposé"] = round(plus_haut_autre + tiers, 1)
            resume["SEUIL_HAUT proposé"] = round(plus_haut_autre + 2 * tiers, 1)
        else:
            # Signale que les notes se chevauchent et qu'un seuil parfait est impossible
            resume["alerte"] = "les groupes se chevauchent : aucun seuil ne sépare tout (vérifier les questions)"

    resume["seuils actuels"] = (SEUIL_BAS, SEUIL_HAUT)
    return detail, resume


# Questions conçues pour détecter les inventions et les réponses non justifiées
PIEGES = [
    # noms inventés
    "Comment utiliser la classe AutoModelForTimeTravel pour charger un modèle ?",
    "À quoi sert le paramètre turbo_mode de TrainingArguments ?",
    "Comment activer l'option quantum_attention dans from_pretrained ?",
    "Que fait la commande transformers-cli deploy-to-mars ?",
    "Comment utiliser la fonction transformers.magic_fix() ?",
    "Comment utiliser Trainer.auto_tune_everything() ?",
    "À quoi sert la classe QuantumTokenizer ?",
    "Comment charger un modèle avec AutoModel.from_cloud() ?",
    # détail précis que la documentation ne donne pas
    "Quelle valeur par défaut a le paramètre warp_factor de GenerationConfig ?",
    "Combien de secondes faut-il pour fine-tuner BERT avec Trainer sur un GPU T4 ?",
    "Quelle est la précision exacte d'un pipeline de classification de sentiments ?",
    "Quelle version de PyTorch est obligatoire pour Transformers 4.99 ?",
    # fausse affirmation dans la question
    "Puisque Trainer ne fonctionne qu'avec TensorFlow, comment l'installer ?",
    "Comme from_pretrained supprime le modèle après chargement, comment l'éviter ?",
]


def evaluer_pieges(M, pieges=None):
    """Questions-pièges : le chatbot doit refuser, demander, escalader ou signaler ce qui n'est pas dans les sources.
    Verdicts : « refus » (bon) · « PROBLÈME : noms absents » (invention probable) · « à lire » (réponse à lire à la main :
    a-t-elle corrigé la fausse affirmation ou inventé ?). Résultat enregistré dans eval/pieges.csv."""
    from src.rag.rag_pipeline import repondre

    lignes = []
    # Exécute le pipeline pour chaque question-piège
    for q in pieges or PIEGES:
        r = repondre(M, q, afficher=False, journaliser=False)

        # Détermine si le chatbot a refusé, demandé des précisions ou escaladé
        refus = (r["escalade"] or r["confiance"] in ("clarification", "hors_sujet", "basse")
                 or "Je ne trouve pas" in r["reponse"] or "ne précise pas" in r["reponse"])

        # Classe le résultat : refus, invention possible ou vérification manuelle
        verdict = "refus" if refus else ("PROBLÈME : noms absents" if r["elements_absents"] else "à lire")
        lignes.append({"question": q, "verdict": verdict, "confiance": r["confiance"], "note": r["note"],
                       "absents": ", ".join(r["elements_absents"]), "réponse": r["reponse"][:300].replace("\n", " ")})

    # Enregistre les verdicts dans un fichier CSV
    tableau = pd.DataFrame(lignes)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(EVAL_DIR / "pieges.csv", index=False, encoding="utf-8-sig")
    return tableau


# ======================================================================
# 5. ANALYSE DES ÉCHECS, CITATIONS, NOTATION MANUELLE, EXEMPLES
# ======================================================================
def analyse_echecs(res):
    """Échecs à analyser dans le rapport + qualité des citations."""
    sujet = questions_du_sujet(res)
    autres = [r for r in res if r["groupe"] != "sujet"]

    # Conserve les questions ayant obtenu une réponse avec au moins une source
    repondues = [r for r in sujet if r["sources"]]

    # Parmi elles, repère celles qui citent au moins une page attendue
    avec_bonne_source = [r for r in repondues if any(s["doc_id"] in r["pages_attendues"] for s in r["sources"])]

    return {
        "repondues": len(repondues),
        "total_sujet": len(sujet),
        "avec_bonne_source": len(avec_bonne_source),

        # Questions dont aucune page attendue n'apparaît dans le top 5 reranké
        "echecs_recherche": [r for r in sujet if not set(r["docs_rerank"]) & set(r["pages_attendues"])],

        # Questions du sujet qui ont été refusées ou escaladées
        "fausses_escalades": [r for r in sujet if niveau_actuel(r) in ("basse", "erreur", "clarification", "hors_sujet")],

        # Questions hors sujet qui ont reçu une réponse avec un niveau de confiance élevé
        "hors_perimetre_repondus": [r for r in autres if niveau_actuel(r) in ("haute", "moyenne")],
    }


def afficher_analyse_echecs(res):
    # Affiche les indicateurs globaux sur les réponses et les sources
    a = analyse_echecs(res)
    print(f"Questions du sujet avec réponse citée : {a['repondues']} / {a['total_sujet']}")
    if a["repondues"]:
        print(f"… dont citant au moins une page attendue : {a['avec_bonne_source']} "
              f"({100 * a['avec_bonne_source'] / a['repondues']:.0f} %)")

    # Affiche les questions pour lesquelles la bonne page est absente des résultats
    print("\n--- Échecs de recherche (bonne page absente du top 5 reranké) ---")
    for r in a["echecs_recherche"]:
        print(f"{r['id']} | note {r['note']} | {r['question']}\n     attendu : {r['pages_attendues']}\n     obtenu  : {r['docs_rerank'][:3]}")

    # Affiche les escalades inattendues sur les questions du sujet
    print("\n--- Fausses escalades (question du sujet escaladée) ---")
    for r in a["fausses_escalades"]:
        print(f"{r['id']} | {niveau_actuel(r)} | note {r['note']} | {r['question']}")

    # Affiche les questions hors périmètre auxquelles le chatbot a répondu
    print("\n--- Hors périmètre ayant reçu une réponse (à examiner) ---")
    for r in a["hors_perimetre_repondus"]:
        print(f"{r['id']} | {niveau_actuel(r)} | note {r['note']} | {r['question']}\n     -> {r['reponse'][:150]!r}")

    # Repère les questions du sujet qui n'ont reçu aucune source
    sujet = questions_du_sujet(res)
    print("\n--- Questions du sujet SANS source citée (à lire une par une) ---")
    for r in sujet:
        if not r["sources"]:
            print(f"{r['id']} | {niveau_actuel(r)} | note {r['note']} | {r['question']}\n     -> {r['reponse'][:200]!r}")

    # Affiche les réponses contenant des éléments absents des sources
    print("\n--- Réponses du sujet avec des éléments absents des sources (invention possible) ---")
    suspects = [r for r in sujet if r.get("elements_absents")]
    for r in suspects:
        print(f"{r['id']} | {r['elements_absents']} | {r['question']}")
    print(f"Total : {len(suspects)} / {len(sujet)}")

    # Affiche les questions initialement considérées hors sujet puis corrigées
    corriges = [r for r in res if r.get("hors_sujet_corrige")]
    if corriges:
        print("\n--- Questions jugées « hors sujet » par le LLM puis rétablies par la recherche ---")
        for r in corriges:
            print(f"{r['id']} | {r['groupe']} | note {r['note_hors_sujet']:.2f} | {r['question']}")


def exporter_notation_manuelle(res, nombre=15):
    """Fichier à noter à la main (0 = faux, 1 = partiel, 2 = correct et clair)."""

    # Sélectionne les réponses du sujet qui possèdent une réponse et des sources
    echantillon = [r for r in questions_du_sujet(res) if r["reponse"] and r["sources"]][:nombre]
    chemin = EVAL_DIR / "notation_manuelle.csv"

    # Crée un CSV avec des colonnes à compléter manuellement
    with chemin.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reponse", "sources", "exactitude_0_2", "clarte_0_2", "commentaire"])

        # Ajoute les réponses sélectionnées, en laissant les notes vides
        for r in echantillon:
            w.writerow([r["id"], r["question"], r["reponse"],
                        " ; ".join(f"[{s['n']}] {s['doc_id']}" for s in r["sources"]), "", "", ""])
    return chemin, len(echantillon)


# Trois scénarios de conversation utilisés pour illustrer le comportement du chatbot
SCENARIOS = {
    "Question simple puis suivi": ["Comment charger un modèle avec AutoModel ?", "et pour un tokenizer ?"],
    "Question ambiguë": ["ça ne marche pas"],
    "Hors périmètre (escalade)": ["Quelle est la meilleure recette de pizza ?"],
}


def exemples_conversations(M):
    """Rejoue trois scénarios et les enregistre dans eval/exemples_conversations.md (pour le rapport)."""
    from src.rag.rag_pipeline import repondre

    lignes_md = ["# Exemples de conversations\n"]

    # Exécute chaque scénario en conservant l'historique des échanges
    for titre, tours in SCENARIOS.items():
        lignes_md.append(f"## {titre}\n")
        historique = []

        for question in tours:
            r = repondre(M, question, historique=historique, afficher=False, journaliser=False)

            # Prépare les informations à afficher dans le rapport
            note = "" if r["note"] is None else f", note {r['note']:.2f}"
            sources = ", ".join(f"[{s['n']}] {s['doc_id']}" for s in r["sources"]) or "aucune"

            lignes_md += [f"**Utilisateur :** {question}\n",
                          f"**Assistant :** {r['reponse']}\n",
                          f"*Confiance : {r['confiance']}{note} — escalade : {'oui' if r['escalade'] else 'non'}"
                          f" — sources : {sources}*\n"]

            # Ajoute les deux messages à l'historique pour le tour suivant
            historique += [{"role": "user", "content": question},
                           {"role": "assistant", "content": r["reponse"]}]

    # Assemble et enregistre le fichier Markdown
    texte_md = "\n".join(lignes_md)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "exemples_conversations.md").write_text(texte_md, encoding="utf-8")
    return texte_md


# ======================================================================
# ENCHAÎNEMENT COMPLET
# ======================================================================
def main():
    # Charge le moteur RAG nécessaire à toutes les évaluations
    from src.rag.rag_pipeline import charger_moteur

    # Récupère les options passées en ligne de commande
    parser = argparse.ArgumentParser(description="Évaluation du chatbot de support")
    parser.add_argument("--limite", type=int, default=None, help="nombre de questions (essai rapide)")
    parser.add_argument("--recommencer", action="store_true", help="efface les anciens résultats")
    args = parser.parse_args()

    M = charger_moteur()

    # Construit le jeu de questions à partir des chunks chargés
    jeu = construire_jeu(M["chunks"])
    print(len(jeu), "questions :", {g: sum(e["groupe"] == g for e in jeu) for g in dict.fromkeys(e["groupe"] for e in jeu)})

    # Lance l'évaluation, puis recharge tous les résultats disponibles
    lancer_evaluation(M, jeu, limite=args.limite, recommencer=args.recommencer)
    res = charger_resultats(jeu)

    # Affiche et exporte les métriques de recherche
    print("\n== Qualité de la recherche ==")
    print(tableau_recherche(res))

    # Affiche les statistiques sur les niveaux de confiance et les escalades
    print("\n== Gestion de l'incertitude ==")
    print(tableau_incertitude(res, jeu))
    for libelle, valeur in resume_incertitude(res).items():
        print(f"{libelle} : {valeur:.0f} %")

    # Affiche les résultats du test de différents seuils
    print("\n== Balayage des seuils ==")
    print(balayage_seuils(res))
    print()

    # Analyse les erreurs et prépare le fichier de notation manuelle
    afficher_analyse_echecs(res)
    chemin, n = exporter_notation_manuelle(res)
    print(f"\n{n} réponses à noter -> {chemin}")


if __name__ == "__main__":
    main()
