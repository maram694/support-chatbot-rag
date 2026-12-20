"""Tests des seuils de confiance et de la lecture des citations."""
from src.rag.confidence import ecart_notes, niveau_confiance
from src.rag.config import SEUIL_BAS, SEUIL_HAUT
from src.rag.llm import construire_contexte, sources_citees


def test_trois_niveaux():
    assert niveau_confiance(SEUIL_HAUT) == "haute"
    assert niveau_confiance(SEUIL_HAUT - 0.01) == "moyenne"
    assert niveau_confiance(SEUIL_BAS) == "moyenne"
    assert niveau_confiance(SEUIL_BAS - 0.01) == "basse"


def test_ecart_notes():
    assert ecart_notes([1.0]) == 0.0
    assert ecart_notes([3.0, 1.0, 1.0]) == 2.0


def test_sources_citees_ignore_le_code():
    assert sources_citees("Voir [1, 2] et `x[0]`.") == [1, 2]
    assert sources_citees("```py\ny = z[3]\n```\nVoir [4].") == [4]


def test_un_numero_par_page():
    chunks = [{"citation_url": "u1", "texte": "a"}, {"citation_url": "u2", "texte": "b"},
              {"citation_url": "u1", "texte": "c"}]
    blocs, pages = construire_contexte(chunks)
    assert blocs[0].startswith("Source [1]") and blocs[1].startswith("Source [2]")
    assert blocs[2].startswith("Source [1]")
    assert set(pages) == {1, 2}
