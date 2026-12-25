# support-chatbot-rag — Assistant de support technique (RAG)

Chatbot de support client pour la documentation **Hugging Face Transformers**, qui répond **en français**.
Projet NLP n°3 (Master DSSD, ESEN) : recherche hybride, reranking, niveau de confiance, escalade vers un humain, journal des requêtes et interface de type support.

## Comment ça marche

```
Question → comprendre (LLM) → recherche hybride → reranking → confiance → réponse citée
           fautes, suivi,     FAISS (BGE-M3)      Qwen3        haute      réponse avec sources [1] [2]
           question vague     + BM25, fusion RRF  top 5        moyenne    + avertissement
                              30 candidats                     basse   →  ticket pour un humain
```

| Situation | Exemple | Résultat |
|---|---|---|
| Question trop vague | « ça ne marche pas » | demande de précision |
| Sans rapport avec Transformers | « recette de pizza » | refus « hors sujet » (pas de ticket) |
| Absente de la documentation | « prix d'un abonnement Enterprise » | pas de réponse, ticket pour un expert |
| Confiance moyenne | question mal couverte | réponse avec avertissement |
| Confiance haute | question de la documentation | réponse citée |

## Résultats (jeu de 46 questions)

**Qualité de la recherche** (30 questions sur le sujet)

| Méthode | Hit@5 | MRR | Passages hors sujet |
|---|---|---|---|
| Sémantique (FAISS) | 100 % | 0,84 | 44,7 % |
| Lexicale (BM25) | 80,0 % | 0,53 | 66,7 % |
| Hybride | 93,3 % | 0,81 | 54,7 % |
| **Hybride + reranking** | 96,7 % | **0,86** | **39,3 %** |

**Comportement du chatbot**

| Groupe | Questions | Résultat |
|---|---|---|
| Sur le sujet | 30 | 83 % en confiance haute, 17 % en moyenne, 0 % en basse |
| Hors sujet | 8 | 8 / 8 refusées |
| Proches mais sans réponse dans la doc | 5 | 5 / 5 escaladées |
| Ambiguës | 3 | 3 / 3 demandes de précision |
| Pièges (éléments inexistants) | 14 | 14 / 14 refusées |

- Erreurs d'exécution : 0 sur 46 questions.
- Fausses escalades : 0 %.
- 29 questions sur 30 citent une des pages attendues.

## Choix techniques

| Élément | Choix |
|---|---|
| Corpus | documentation Hugging Face Transformers (anglais), commit figé |
| Passages | environ 220 mots, titres conservés, code jamais coupé (4 115 passages) |
| Embeddings | BGE-M3, local |
| Index | FAISS (cosinus) + BM25, fusion RRF, 30 candidats |
| Reranking | Qwen3-Reranker-0.6B, local (GPU), 5 passages gardés |
| LLM | NVIDIA nemotron-3.5-lightning-30b-a3b (API) |
| Confiance | haute si note ≥ **6,0** ; moyenne si ≥ **4,0** ; sinon basse (escalade) |

Les seuils sont dans `src/rag/config.py`. La note du reranker n'est pas une probabilité.

## Structure du dépôt

```
support-chatbot-rag/
├── src/rag/
│   ├── config.py         chemins, modèles, paramètres, seuils
│   ├── preprocessing.py  corpus, nettoyage, sélection, découpage
│   ├── embeddings.py     BGE-M3
│   ├── vector_store.py   index FAISS et BM25
│   ├── retrieval.py      recherche hybride (RRF)
│   ├── reranker.py       reranking local
│   ├── llm.py            compréhension, génération, citations
│   ├── confidence.py     confiance, escalade, tickets, journal
│   ├── evaluation.py     évaluation sur les 46 questions
│   └── rag_pipeline.py   pipeline complet
├── app_pages/            pages Streamlit : chat, historique, statistiques
├── streamlit_app.py      application
├── config.json           modèles et commit du corpus
└── requirements.txt
```

## Lancer le projet

1. Ouvrir le notebook dans Google Colab avec un GPU (T4).
2. Enregistrer la clé `NVIDIA_API_KEY` (une seule ligne) dans les secrets Colab.
3. Exécuter les cellules dans l'ordre : environnement, corpus, embeddings, index, moteur, évaluation.
4. Lancer l'application : `streamlit run streamlit_app.py`.

## Fidélité aux sources

- Le LLM ne reçoit que les passages dont la note est proche de la meilleure (écart de 1,5 au plus, 2 passages au minimum).
- Il répond uniquement avec les passages, copie le code à l'identique et cite chaque information.
- Les noms techniques absents des passages sont signalés à l'utilisateur et enregistrés dans le journal.

## Limites

Le reranker et l'embedding demandent un GPU ; le LLM est accessible par API ; le corpus est en anglais et figé à un commit.
