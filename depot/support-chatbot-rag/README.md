# support-chatbot-rag — Assistant de support technique (RAG)

Chatbot de support client pour la documentation **Hugging Face Transformers**, en français.
Projet NLP n°3 (Master DSSD) : pipeline RAG avec recherche hybride, re-ranking, score de
confiance, escalade vers un humain, journal des requêtes et interface de type support.

## Pipeline d'une question

```
Question ──► comprendre (LLM) ──► recherche hybride ──► reranking ──► confiance ──► réponse citée
             fautes, suivi,       FAISS (BGE-M3)        NVIDIA        haute      LLM, sources [1] [2]
             question vague       + BM25, fusion RRF    top 5         moyenne    + avertissement
                                  30 candidats                        basse  ──► ticket pour un humain
```

## Structure du dépôt

```
support-chatbot-rag/
├── src/rag/
│   ├── config.py          chemins, modèles, paramètres, seuils, clé API, utilitaires JSONL
│   ├── preprocessing.py   corpus figé (commit), manifeste, nettoyage, sélection, chunking
│   ├── embeddings.py      BGE-M3 : vecteurs des chunks et des questions
│   ├── vector_store.py    index FAISS (sens) et BM25 (mots exacts)
│   ├── retrieval.py       recherche dense, mots, hybride (RRF)
│   ├── reranker.py        reranking NVIDIA (top 30 -> top 5)
│   ├── llm.py             prompts, compréhension de la question, génération, citations
│   ├── confidence.py      niveaux de confiance, escalade, tickets, journal
│   ├── rag_pipeline.py    charger_moteur() et repondre() : le point d'entrée du pipeline
│   └── evaluation.py      46 questions, Hit@5 / MRR, incertitude, seuils, échecs
├── app_pages/             pages Streamlit : chat.py, history.py, statistics.py
├── streamlit_app.py       style, menu, choix de la page (aucune logique RAG)
├── data/raw/              documentation brute (générée)
├── data/processed/        chunks, embeddings, index (générés)
├── tests/                 pytest (nettoyage, chunking, confiance, recherche)
├── logs/                  requetes.jsonl, tickets.jsonl, retours.jsonl (générés)
├── models/                cache des modèles téléchargés (BGE-M3)
├── requirements.txt
└── README.md
```

L'interface, l'évaluation et la ligne de commande appellent toutes `repondre(M, question, ...)`
de `rag_pipeline.py` : la logique RAG n'existe qu'à un seul endroit.
Le dossier `eval/` (résultats d'évaluation) est créé automatiquement.

## Prérequis

- Python 3.10 ou plus, `git`
- Une clé API NVIDIA (build.nvidia.com) pour le LLM et le reranker
- Un **GPU** pour encoder le corpus une fois (Colab : T4 gratuit). Ensuite, le processeur suffit
  pour encoder les questions.

## Installation

```bash
git clone <url-du-depot> support-chatbot-rag
cd support-chatbot-rag
pip install -r requirements.txt
export NVIDIA_API_KEY="nvapi-..."      # Windows PowerShell : $env:NVIDIA_API_KEY="nvapi-..."
```

La clé n'est jamais écrite dans un fichier du dépôt.

## Exécution

Les étapes 1 à 3 se font **une seule fois** (le résultat reste dans `data/processed/`).

```bash
python -m src.rag.preprocessing   # 1. récupère la doc (commit figé), nettoie, découpe en chunks
python -m src.rag.embeddings      # 2. encode les chunks avec BGE-M3 (GPU requis)
python -m src.rag.vector_store    # 3. construit et enregistre l'index FAISS

python -m src.rag.rag_pipeline "Comment charger un modèle avec AutoModel ?"   # essai en terminal
streamlit run streamlit_app.py    # 4. interface de support (chat, historique, statistiques)
python -m src.rag.evaluation      # 5. évaluation (10 à 15 min) ; --limite 5 pour un essai rapide
python -m pytest                  # tests unitaires (sans GPU ni API)
```

### Sur Google Colab

```python
from google.colab import drive; drive.mount("/content/drive")
!git clone <url-du-depot> /content/support-chatbot-rag
%cd /content/support-chatbot-rag
!pip -q install -r requirements.txt
import os
os.environ["SUPPORT_RAG_DIR"] = "/content/drive/MyDrive/support-rag-hf-v2"   # données et journaux sur Drive
# la clé NVIDIA_API_KEY est lue dans les Secrets Colab
!python -m src.rag.preprocessing
```

`SUPPORT_RAG_DIR` redirige `data/`, `logs/`, `eval/` et `models/` vers Drive : rien n'est perdu
quand la session s'arrête. Pour ouvrir l'interface, lancez `streamlit run streamlit_app.py`
en arrière-plan puis exposez le port 8501 (cloudflared).

## Utiliser le pipeline dans un notebook

```python
from src.rag.rag_pipeline import charger_moteur, repondre
M = charger_moteur()
repondre(M, "Comment charger un modèle avec AutoModel ?", afficher=True)
```

## Choix techniques

| Élément | Choix | Raison |
|---|---|---|
| Corpus | Doc Hugging Face Transformers, commit figé | citations et résultats reproductibles |
| Chunks | ≤ 220 mots, titres conservés, code jamais coupé | passages citables et lisibles |
| Embeddings | BGE-M3, local | multilingue ; pas de filtre de contenu de l'API |
| Index | FAISS (cosinus) + BM25, fusion RRF | sens + termes techniques exacts |
| Reranking | NVIDIA nemotron-3.5-rerank-8b | moins de passages hors sujet |
| LLM | NVIDIA nemotron-3.5-lightning-30b-a3b | API gratuite, réponses en français |
| Confiance | seuils sur la note du reranker | escalade humaine si note < -2,7 |

Les seuils (`SEUIL_HAUT`, `SEUIL_BAS`) sont dans `src/rag/config.py` et vérifiés par
`balayage_seuils()` dans `evaluation.py`.

## Précision des réponses et fidélité aux sources

- Le LLM ne reçoit que les passages dont la note est proche de la meilleure (`ECART_PASSAGES = 1.5`,
  au moins `MIN_PASSAGES = 2`) : un passage hors sujet dans le contexte rend la réponse longue et imprécise.
  Le panneau « Passages retrouvés » affiche toujours les 5 passages du reranker.
- La consigne (`CONSIGNE_REPONSE`, `src/rag/llm.py`) impose : réponse directe d'abord, uniquement ce qui est
  dans les passages, code copié à l'identique, citation après chaque information, aucune connaissance extérieure.
- Après chaque réponse, les noms techniques (classes, fonctions, paramètres) absents des passages sont
  signalés à l'utilisateur et enregistrés dans le journal (`elements_absents`).

## Limites

Seuils calibrés sur un petit jeu de questions ; la note du reranker n'est pas une probabilité ;
corpus en anglais ; le LLM peut se tromper, d'où les sources affichées ; quelques chunks de code
dépassent 220 mots (les blocs de code ne sont jamais coupés).
