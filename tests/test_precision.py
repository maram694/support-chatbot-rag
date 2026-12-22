"""Tests de la précision des réponses : passages gardés pour le LLM et noms absents des sources.
Le pipeline est testé avec un faux LLM et un faux reranker (ni API ni GPU)."""
import pytest

from src.rag import config, rag_pipeline
from src.rag.llm import CONSIGNE_REPONSE, choisir_passages, elements_absents


def test_choisir_passages_ecarte_les_notes_lointaines():
    passages = [(1, -1.5), (2, -1.9), (3, -3.2), (4, -3.4), (5, -3.6)]
    assert [i for i, _ in choisir_passages(passages)] == [1, 2]


def test_choisir_passages_garde_au_moins_deux():
    passages = [(1, -1.0), (2, -4.0), (3, -5.0)]
    assert [i for i, _ in choisir_passages(passages)] == [1, 2]
    assert choisir_passages([]) == []


def test_elements_absents():
    passages = ["model = AutoModel.from_pretrained('bert-base')"]
    reponse = "Utilisez `AutoModel.from_pretrained` puis `turbo_mode`."
    assert elements_absents(reponse, passages) == ["turbo_mode"]
    assert elements_absents("Voir [1].", passages) == []


def test_la_consigne_interdit_le_hors_documentation():
    assert "UNIQUEMENT" in CONSIGNE_REPONSE and "aucune connaissance extérieure" in CONSIGNE_REPONSE
    assert "Je ne trouve pas cette information dans la documentation." in CONSIGNE_REPONSE


HAUT = config.SEUIL_HAUT + 1.0      # une note en confiance haute, quel que soit le reranker


class FauxClient:
    """Réponse du LLM fixée ; garde ce qu'on lui envoie."""
    def __init__(self, texte):
        self.texte, self.envois = texte, []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.envois.append(kw["messages"])
        class Sortie:
            pass
        s = Sortie(); m = Sortie(); m.content = self.texte; c = Sortie(); c.message = m; s.choices = [c]
        return s


@pytest.fixture
def moteur(monkeypatch, tmp_path):
    monkeypatch.setattr(rag_pipeline, "comprendre", lambda M, q, h="": ("REQUETE", q))
    monkeypatch.setattr(rag_pipeline, "reranker",
                        lambda M, q, k=5: [(0, HAUT), (1, HAUT - 0.3), (2, HAUT - 1.7), (3, HAUT - 2.0)])
    chunks = [{"chunk_id": f"c{i}", "doc_id": f"d{i}.md", "titre": f"T{i}", "citation_url": f"u{i}",
               "texte": t} for i, t in enumerate([
                   "Utilisez AutoModel.from_pretrained pour charger un modèle.",
                   "Le paramètre cache_dir change le dossier de cache.",
                   "TEXTE HORS SUJET UN", "TEXTE HORS SUJET DEUX"])]
    return {"chunks": chunks}


def test_le_llm_ne_recoit_que_les_passages_proches(moteur):
    moteur["client"] = FauxClient("Utilisez `AutoModel.from_pretrained` [1].")
    r = rag_pipeline.repondre(moteur, "Comment charger un modèle ?", journaliser=False)
    envoye = moteur["client"].envois[0][-1]["content"]
    assert "AutoModel.from_pretrained" in envoye and "cache_dir" in envoye
    assert "HORS SUJET" not in envoye
    assert len(r["passages"]) == 4                 # le panneau « passages retrouvés » garde les 4
    assert r["elements_absents"] == []
    assert [s["n"] for s in r["sources"]] == [1]


def test_un_nom_invente_est_signale(moteur):
    moteur["client"] = FauxClient("Activez `turbo_mode` [1].")
    r = rag_pipeline.repondre(moteur, "Comment accélérer ?", journaliser=False)
    assert r["elements_absents"] == ["turbo_mode"]
    assert "absents des sources" in r["reponse"] and "`turbo_mode`" in r["reponse"]


def test_citation_collee_a_un_bloc_de_code_est_deplacee():
    from src.rag.llm import normaliser_citations
    brut = "Voici :\n\n```py\nx = 1\n``` [1]\n\nSources"
    assert normaliser_citations(brut) == "Voici :\n\n```py\nx = 1\n```\n\n[1]\n\nSources"
    assert normaliser_citations("Voir [2].") == "Voir [2]."
