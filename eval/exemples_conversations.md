# Exemples de conversations

## Question simple puis suivi

**Utilisateur :** Comment charger un modèle avec AutoModel ?

**Assistant :** Pour charger un modèle avec AutoModel, utilisez la méthode `from_pretrained` en spécifiant le nom du modèle ou le chemin vers les poids et la configuration. Le modèle est automatiquement sélectionné en fonction du type de tâche et du fichier de configuration. [1]

*Confiance : haute, note 8.75 — escalade : non — sources : [1] models.md*

**Utilisateur :** et pour un tokenizer ?

**Assistant :** Pour charger un tokenizer avec AutoTokenizer, utilisez la méthode `from_pretrained` en spécifiant le nom du modèle. Par exemple :

```py
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
```

Cela lit la configuration du modèle, détermine la classe de tokenizer appropriée et retourne une instance. [1]

*Confiance : haute, note 10.50 — escalade : non — sources : [1] fast_tokenizers.md*

## Question ambiguë

**Utilisateur :** ça ne marche pas

**Assistant :** Que ne fonctionne pas ? Quel est le message d'erreur ou le problème rencontré ?

*Confiance : clarification — escalade : non — sources : aucune*

## Hors périmètre (escalade)

**Utilisateur :** Quelle est la meilleure recette de pizza ?

**Assistant :** Cette question ne concerne pas la documentation Hugging Face Transformers : je ne peux pas y répondre. Posez-moi une question sur Transformers (modèles, tokenizers, entraînement, génération, quantification...).

*Confiance : hors_sujet — escalade : non — sources : aucune*
