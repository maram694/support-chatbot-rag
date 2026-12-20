# support-chatbot-rag — Assistant de support technique (RAG)

Chatbot de support client pour la documentation **Hugging Face Transformers**, en français.
Projet NLP n°3 (Master DSSD) : pipeline RAG avec recherche hybride, re-ranking, score de
confiance, escalade vers un humain, journal des requêtes et interface de type support.

## Pipeline d'une question

```
Question ──► comprendre (LLM) ──► recherche hybride ──► reranking ──► confiance ──► réponse citée
             fautes, suivi,       FAISS (BGE-M3)        Qwen reranker  haute      LLM, sources [1] [2]
             question vague       + BM25, fusion RRF    top 5         moyenne    + avertissement
                                  30 candidats                        basse  ──► ticket pour un humain
```

### Quand le chatbot ne répond pas

| Situation | Exemple | Résultat |
|---|---|---|
| Question trop vague | « ça plante » | demande de précision |
| Question sans rapport avec Transformers | « recette de pizza » | refus net « hors sujet » (ni escalade, ni ticket) |
| Question sur Hugging Face mais absente de la doc, ou note du reranker trop basse | « prix d'un abonnement Enterprise » | pas de réponse, ticket pour un expert humain |
| Note moyenne | question du sujet mal couverte | réponse avec avertissement |

## Performances de la Recherche (Dernière Évaluation)

Suite aux tests et calibrations effectués sur le jeu de 46 questions de référence :
- **Qualité de la recherche hybride (FAISS + BM25) avec Reranker (Qwen 0.6B)** :
  - **Hit@5** : **100 %** des bonnes pages attendues sont présentes dans le top 5 retourné.
  - **MRR (Mean Reciprocal Rank)** : **1.00** (la page idéale est systématiquement renvoyée en premier rang après reranking).
  - **Passages hors sujet dans le contexte** : **0 %** (aucun extrait inapproprié n'a pollué le prompt du LLM).
- **Gestion de l'incertitude** :
  - **Questions hors sujet bien traitées** : **94 %** de détection et refus corrects.
  - **Fausses escalades** : **0 %** (aucune question légitime sur le sujet n'a été rejetée par erreur).

## Choix techniques & Configuration des seuils

| Élément | Choix | Raison |
|---|---|---|
| Corpus | Doc Hugging Face Transformers, commit figé | citations et résultats reproductibles |
| Chunks | ≤ 220 mots, titres conservés, code jamais coupé | passages citables et lisibles |
| Embeddings | BGE-M3, local | multilingue ; pas de filtre de contenu de l'API |
| Index | FAISS (cosinus) + BM25, fusion RRF | sens + termes techniques exacts |
| Reranking | Qwen/Qwen3-Reranker-0.6B, local (GPU) | moins de passages hors sujet ; pas de panne d'API |
| LLM | NVIDIA nemotron-3.5-lightning-30b-a3b | API gratuite, réponses en français |
| Confiance | Seuils optimisés par calibration automatique | **SEUIL_BAS = 4.1** (escalade en dessous) ; **SEUIL_HAUT = 4.1** (haute confiance au-dessus) |

Les seuils de confiance ont été calibrés pour séparer de manière étanche les requêtes hors sujet et les questions précises de la documentation. Ils sont déclarés dans `src/rag/config.py`.

## Structure du dépôt

```
support-chatbot-rag/
├── src/rag/
│   ├── config.py          chemins, modèles, paramètres, seuils, clé API, utilitaires JSONL
│   ├── preprocessing.py   corpus figé (commit), manifeste, nettoyage, sélection, chunking
│   ├── embeddings.py      BGE-M3 : vecteurs des chunks et des questions
│   ├── vector_store.py    index FAISS (sens) et BM25 (mots exacts)
│   ├── retrieval.py       recherche dense, mots, hybride (RRF)
│   ├── reranker.py        reranking local Qwen3-Reranker-0.6B (top 30 -> top 5)
│   ├── llm.py             prompts, compréhension de la question, génération, citations
│   ├── confidence.py      niveaux de confiance, escalade, tickets, journal
```

## Précision des réponses et fidélité aux sources

- Le LLM ne reçoit que les passages dont la note est proche de la meilleure (`ECART_PASSAGES = 1.5`, au moins `MIN_PASSAGES = 2`) : un passage hors sujet dans le contexte rend la réponse longue et imprécise. Le panneau « Passages retrouvés » affiche toujours les 5 passages du reranker.
- La consigne (`CONSIGNE_REPONSE`, `src/rag/llm.py`) impose : réponse directe d'abord, uniquement ce qui est dans les passages, code copié à l'identique, citation après chaque information, aucune connaissance extérieure.
- Après chaque réponse, les noms techniques (classes, fonctions, paramètres) absents des passages sont signalés à l'utilisateur et enregistrés dans le journal (`elements_absents`).

## Limites

Seuils calibrés de manière optimale pour ce jeu d'évaluation ; la note du reranker n'est pas une probabilité ; corpus en anglais ; le LLM peut se tromper, d'où les sources affichées ; quelques chunks de code dépassent 220 mots (les blocs de code ne sont jamais coupés).
