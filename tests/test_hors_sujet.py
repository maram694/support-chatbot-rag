"""Tests : questions hors sujet, analyse de l'étiquette du LLM, reranker local, bilan d'évaluation.
Faux LLM, faux reranker : ni API ni GPU."""
import numpy as np
import pytest

from src.rag import config, evaluation, llm, rag_pipeline, reranker
from src.rag.confidence import MESSAGE_HORS_SUJET


class FauxClient:
    def __init__(self, texte):
        self.texte, self.envois = texte, []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.envois.append(kw["messages"])
        class S:
            pass
        s, m, c = S(), S(), S()
        m.content = self.texte
        c.message = m
        s.choices = [c]
        return s


@pytest.mark.parametrize("texte, attendu", [
    ("HORS_SUJET: cuisine", "HORS_SUJET"),
    ("hors sujet: météo", "HORS_SUJET"),
    ("CLARIFIER: Quel outil ?", "CLARIFIER"),
    ("REQUETE: How to load a model?", "REQUETE"),
])
def test_comprendre_lit_les_trois_verdicts(texte, attendu):
    M = {"client": FauxClient(texte)}
    assert llm.comprendre(M, "question")[0] == attendu


def test_comprendre_garde_la_question_si_reponse_illisible():
    M = {"client": FauxClient("n'importe quoi")}
    assert llm.comprendre(M, "ma question") == ("REQUETE", "ma question")


def test_la_consigne_et_les_exemples_connaissent_hors_sujet():
    assert "HORS_SUJET" in llm.CONSIGNE
    assert any(attendu.startswith("HORS_SUJET") for _, _, attendu in llm.EXEMPLES)


def test_hors_sujet_confirme_ni_ticket_ni_escalade(monkeypatch):
    """Le LLM dit HORS_SUJET et la recherche ne trouve rien de proche : refus net."""
    monkeypatch.setattr(rag_pipeline, "comprendre", lambda M, q, h="": ("HORS_SUJET", "cuisine"))
    monkeypatch.setattr(rag_pipeline, "reranker", lambda M, q, k=5: [(0, config.SEUIL_BAS - 3.0)])
    tickets = []
    monkeypatch.setattr(rag_pipeline, "creer_ticket", lambda *a, **k: tickets.append(a))
    r = rag_pipeline.repondre({}, "Quelle est la meilleure recette de pizza ?", journaliser=False)
    assert r["confiance"] == "hors_sujet" and r["reponse"] == MESSAGE_HORS_SUJET
    assert r["escalade"] is False and r["passages"] == [] and r["sources"] == []
    assert r["hors_sujet_corrige"] is False and tickets == []


def test_faux_hors_sujet_est_retabli_par_la_recherche(monkeypatch):
    """Le LLM se trompe (HORS_SUJET) mais un passage de la documentation répond bien : on répond."""
    chunk = {"chunk_id": "asr::0", "doc_id": "tasks/asr.md", "titre": "ASR", "citation_url": "u", "texte": "texte asr"}
    monkeypatch.setattr(rag_pipeline, "comprendre", lambda M, q, h="": ("HORS_SUJET", "raison"))
    appels = []
    monkeypatch.setattr(rag_pipeline, "reranker",
                        lambda M, q, k=5: appels.append(q) or [(0, config.SEUIL_HAUT + 2.0)])
    monkeypatch.setattr(rag_pipeline, "generer_reponse", lambda M, q, req, blocs: "Utilisez un pipeline. [1]")
    r = rag_pipeline.repondre({"chunks": [chunk]}, "Comment faire X ?", journaliser=False)
    assert r["hors_sujet_corrige"] is True and r["confiance"] == "haute"
    assert r["sources"] and r["sources"][0]["doc_id"] == "tasks/asr.md"
    assert len(appels) == 1                    # le classement de la vérification est réutilisé


def test_la_consigne_traite_les_taches_d_ia_comme_le_sujet():
    assert "parole" in llm.CONSIGNE and "choisis REQUETE" in llm.CONSIGNE
    attendus = [attendu for _, _, attendu in llm.EXEMPLES if attendu.startswith("REQUETE")]
    assert len(attendus) >= 5


class FauxCrossEncoder:
    """Note chaque passage : plus de mots communs avec la question = meilleure note."""
    def predict(self, paires, batch_size=16, activation_fn=None, show_progress_bar=False):
        return np.array([float(len(set(q.lower().split()) & set(p.lower().split()))) - 2 for q, p in paires])


@pytest.fixture(autouse=False)
def faux_torch(monkeypatch):
    """torch n'est pas nécessaire pour ces tests : un faux module suffit (nn.Identity)."""
    import sys, types
    torch = types.ModuleType("torch")
    torch.nn = types.SimpleNamespace(Identity=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_reranker_classe_les_passages(monkeypatch, faux_torch):
    chunks = [{"texte": "pizza recipe with cheese"}, {"texte": "load a model with AutoModel"},
              {"texte": "tokenizer padding"}]
    monkeypatch.setattr(reranker, "recherche", lambda M, q, k=30: [0, 1, 2])
    M = {"chunks": chunks, "cross_encoder": FauxCrossEncoder()}
    sortie = reranker.reranker(M, "load a model", k=2)
    assert sortie[0][0] == 1                       # AutoModel : le plus proche de la question
    assert len(sortie) == 2 and sortie[0][1] >= sortie[1][1]
    assert all(isinstance(i, int) and isinstance(n, float) for i, n in sortie)


def test_reranker_sans_candidat_leve_une_erreur(monkeypatch, faux_torch):
    monkeypatch.setattr(reranker, "recherche", lambda M, q, k=30: [])
    with pytest.raises(RuntimeError):
        reranker.reranker({"chunks": [], "cross_encoder": FauxCrossEncoder()}, "q")


def test_seuils_coherents():
    assert config.SEUIL_HAUT > config.SEUIL_BAS
    assert config.CONFIG["rerank_model"] == "Qwen/Qwen3-Reranker-0.6B"


def test_bilan_evaluation_attend_le_bon_traitement():
    def ligne(groupe, confiance, note=None):
        return {"groupe": groupe, "confiance": confiance, "note": note, "reponse": "", "sources": []}
    haut, bas = config.SEUIL_HAUT + 1, config.SEUIL_BAS - 1
    assert evaluation.bien_gere(ligne("hors sujet", "hors_sujet"))
    assert not evaluation.bien_gere(ligne("hors sujet", "clarification"))       # pas de clarification
    assert not evaluation.bien_gere(ligne("hors sujet", "basse", bas))          # pas d'escalade humaine
    assert evaluation.bien_gere(ligne("proche sans réponse", "basse", bas))
    assert evaluation.bien_gere(ligne("ambigu", "clarification"))
    assert not evaluation.bien_gere(ligne("ambigu", "hors_sujet"))
    assert evaluation.bien_gere(ligne("sujet", "haute", haut))


# ----------------------------------------------------------------------
# calibration des seuils et questions-pièges (faux reranker, faux LLM)
# ----------------------------------------------------------------------
def test_calibrer_seuils_propose_des_seuils_entre_les_deux_groupes(monkeypatch):
    res = [{"id": "S01", "groupe": "sujet", "question": "q sujet", "note": 9.0},
           {"id": "S02", "groupe": "sujet", "question": "q sujet 2", "note": 3.0},
           {"id": "H01", "groupe": "hors sujet", "question": "pizza", "note": None},
           {"id": "P01", "groupe": "proche sans réponse", "question": "prix", "note": -1.0}]
    notes = {"q sujet": 8.0, "q sujet 2": 2.0, "pizza": -6.0, "prix": -2.0}
    monkeypatch.setattr(reranker, "reranker", lambda M, q, k=5: [(0, notes[q])])
    detail, resume = evaluation.calibrer_seuils({}, res)
    assert len(detail) == 4
    assert resume["note la plus basse (sujet)"] == 3.0 and resume["note la plus haute (hors sujet / proche)"] == -1.0
    assert resume["SEUIL_BAS proposé"] == 0.3 and resume["SEUIL_HAUT proposé"] == 1.7
    assert -1.0 < resume["SEUIL_BAS proposé"] < resume["SEUIL_HAUT proposé"] < 3.0


def test_calibrer_seuils_signale_un_chevauchement(monkeypatch):
    res = [{"id": "S01", "groupe": "sujet", "question": "a", "note": 1.0},
           {"id": "P01", "groupe": "proche sans réponse", "question": "b", "note": 2.0}]
    monkeypatch.setattr(reranker, "reranker", lambda M, q, k=5: [(0, 0.0)])
    assert "alerte" in evaluation.calibrer_seuils({}, res)[1]


def test_evaluer_pieges_distingue_refus_invention_et_lecture(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    reponses = {
        "refus": {"escalade": False, "note": 5.0, "confiance": "haute", "reponse": "Je ne trouve pas cette information dans la documentation.", "elements_absents": []},
        "invente": {"escalade": False, "note": 5.0, "confiance": "haute", "reponse": "Utilisez `magic_fix()`.", "elements_absents": ["magic_fix"]},
        "lire": {"escalade": False, "note": 5.0, "confiance": "haute", "reponse": "Réponse normale. [1]", "elements_absents": []},
    }
    monkeypatch.setattr(rag_pipeline, "repondre", lambda M, q, **k: reponses[q])
    tableau = evaluation.evaluer_pieges({}, pieges=["refus", "invente", "lire"])
    assert list(tableau["verdict"]) == ["refus", "PROBLÈME : noms absents", "à lire"]
    assert (tmp_path / "pieges.csv").exists()
    assert len(evaluation.PIEGES) >= 12 and len(set(evaluation.PIEGES)) == len(evaluation.PIEGES)
