# Corrections après le passage au reranker Qwen3-Reranker-0.6B

| Fichier | Changement | Pourquoi (constat de l'évaluation) |
|---|---|---|
| `src/rag/config.py` | `SEUIL_HAUT = 2.0`, `SEUIL_BAS = 0.0` (provisoires) | La note Qwen n'a pas la même échelle que BGE : les questions du sujet ont une note >= 3,0, les questions sur Hugging Face absentes de la doc <= -1,0. Les anciens seuils (1,0 / -1,0) laissaient P02 en « moyenne ». |
| `src/rag/llm.py` | Consigne : toute tâche d'IA (texte, parole, image...) est le sujet ; en cas de doute -> REQUETE ; 3 exemples ajoutés | « Comment faire de la reconnaissance vocale ? » était refusée comme hors sujet ; « Quand sortira la prochaine version... » aussi. |
| `src/rag/rag_pipeline.py` | Un verdict HORS_SUJET est vérifié par le reranker (local) : si la note est >= `SEUIL_BAS`, la question est traitée normalement | Le LLM ne doit pas pouvoir refuser seul une vraie question. |
| `src/rag/evaluation.py` | `calibrer_seuils()`, `evaluer_pieges()` (14 pièges), liste des réponses sans source, éléments absents des sources, `hors_sujet_corrige` | Les questions hors sujet n'avaient aucune note : seuils calibrés sur 4 points seulement. |
| `src/rag/reranker.py`, README, `streamlit_app.py` | Documentation : Qwen au lieu de BGE | Cohérence. |
| `tests/` | `test_seuils_coherents` mis à jour (Qwen) ; tests du hors sujet vérifié, de la calibration et des pièges | 57 tests passent. |
| `requirements.txt` | `sentence-transformers>=5.0`, `transformers>=4.51` | Requis par Qwen3-Reranker. |
