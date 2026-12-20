"""Tests du nettoyage et du découpage (le « garde-fou » du notebook, devenu test automatique)."""
import pytest

from src.rag.preprocessing import (
    decouper_document, decouper_tableau, fusionner, nettoyer_texte,
)

CAS = [
    ("code en ligne",        "voir `file_utils.py` ici", "voir `file_utils.py` ici"),
    ("bloc de code",         "a\n\n```py\nx = [1](2)\n<div>t</div>\n```\n\nb", "a\n\n```py\nx = [1](2)\n<div>t</div>\n```\n\nb"),
    ("référence",            "[`Trainer`] et [`~PreTrainedModel.generate`].", "`Trainer` et `generate`."),
    ("tokens spéciaux",      "le token <mask> et <unk>", "le token <mask> et <unk>"),
    ("entité sans ;",        "x https://a.org/?id=1&section=2 y", "x https://a.org/?id=1&section=2 y"),
    ("entité décodée",       "a &lt;unk&gt; b", "a <unk> b"),
    ("br",                   "a<br>b", "a\nb"),
    ("script",               "a<script>x=1</script>b", "ab"),
    ("NFC + invisibles",     "e\u0301te\u0301\u200b", "été"),
    ("flax",                 "<flax>\nF\n</flax>", "Flax :\n\nF"),
    ("badge HTML",           '<img alt="TensorFlow" src="https://img.shields.io/badge/x">', ""),
    ("badge markdown",       "![PyTorch](https://img.shields.io/badge/PyTorch-x) texte", "texte"),
    ("callout",              "> [!TIP]\n> Use `pipeline`.\n\nsuite", "Tip: Use `pipeline`.\n\nsuite"),
    ("callout multi-lignes", "> [!WARNING]\n> Un.\n> Deux.\n", "Warning: Un.\nDeux."),
    ("code dans callout",    "> [!NOTE]\n> Lancer :\n>\n> ```bash\n> pip install x\n> ```\n", "Note: Lancer :\n\n```bash\npip install x\n```"),
    ("callout dans un code", "```md\n> [!TIP]\n> garder\n```", "```md\n> [!TIP]\n> garder\n```"),
    ("citation normale",     "> une citation\n", "> une citation"),
    ("literalinclude",       'a<literalinclude>\n{"path": "x.py"}\n</literalinclude>b', "ab"),
    ("3 backticks en ligne", "voir ```x<div>y``` ici", "voir ```x<div>y``` ici"),
    ("code indenté",         "Titre\n\n    <div>code</div>", "Titre\n\n    <div>code</div>"),
    ("code en citation",     "> ```html\n> <div>x</div>\n> ```", "> ```html\n> <div>x</div>\n> ```"),
    ("lien à crochets",      "[voir [1]](https://a.org)", "voir [1]"),
    ("code non modifié",     "```py\nx = 'a\xa0b\u200b'\n```", "```py\nx = 'a\xa0b\u200b'\n```"),
]

@pytest.mark.parametrize("nom, entree, attendu", CAS, ids=[c[0] for c in CAS])
def test_nettoyage(nom, entree, attendu):
    assert nettoyer_texte(entree) == attendu


def test_un_titre_ferme_le_chunk_precedent():
    texte = "# A\n\nPremier texte.\n\n## B\n\nSecond texte."
    chunks, _ = decouper_document(texte)
    assert len(chunks) == 2
    assert chunks[0].startswith("# A") and "Premier texte." in chunks[0]
    assert "## B" in chunks[1] and "Second texte." in chunks[1]
    assert "Second texte." not in chunks[0]


def test_bloc_de_code_jamais_coupe():
    code = "```py\n" + "\n".join(f"x{i} = {i}" for i in range(400)) + "\n```"
    chunks, _ = decouper_document("# T\n\n" + code)
    assert any(code in c for c in chunks)


def test_fusion_des_passages_trop_courts():
    assert len(fusionner(["# T\n\nUn mot.", "# T\n\nUn autre mot."])) == 1


def test_grand_tableau_decoupe_avec_entete():
    lignes = ["| a | b |", "|---|---|"] + [f"| {'mot ' * 20}{i} | {'mot ' * 20} |" for i in range(40)]
    parties = decouper_tableau({"texte": "Titre\n" + "\n".join(lignes)})
    assert parties and len(parties) > 1
    assert all("| a | b |" in p for p in parties)
