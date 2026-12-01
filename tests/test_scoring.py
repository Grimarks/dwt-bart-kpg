"""Behaviour of the scoring pipeline used for every number in the paper:
evaluation/evaluate.py (DeepKPG) through the per-document replica in evaluation/paired_bootstrap.py, with <peos>
removed as in evaluation/evaluate_nopeos.py and present/absent decided on the ORIGINAL title+abstract.
Each test writes a one-document reference file ({"src", "tgt"}) and a hypothesis file, reads them with the release
readers, and checks precision/recall at M (and at 5 where relevant).
Run:  python -m pytest tests/ -q"""
import json
import os
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "evaluation"))
import evaluate_nopeos as NP  # noqa: E402
import paired_bootstrap as PB  # noqa: E402

E = PB.load_evaluate(os.path.join(REPO, "evaluation", "evaluate.py"))
SCORER = PB.DocScorer(E, ["5", "M"])
SRC = "a study of neural networks <eos> we train neural networks for image tasks ."
TGT = "neural networks;<peos>;deep learning"          # one present, one absent reference keyphrase


def score_docs(tmp_path, docs):
    """docs: list of (src, tgt, hypothesis line). Returns (per-doc scores dict, per-doc target counts)."""
    ref, hyp = tmp_path / "ref.json", tmp_path / "hyp.txt"
    ref.write_text("".join(json.dumps({"src": s, "tgt": t}) + "\n" for s, t, _ in docs), encoding="utf-8")
    hyp.write_text("".join(h + "\n" for _, _, h in docs), encoding="utf-8")
    src, refs = PB.read_references(str(ref), keep_peos=False)
    out, n_trg = SCORER.score(SCORER.prepare_sources(src, refs), PB.read_hypotheses(str(hyp), keep_peos=False))
    return {(t, str(k), m): v for (t, k, m), v in out.items()}, n_trg


def at_m(sc, i=0):
    return {(t, m): float(sc[(t, "M", m)][i]) for t in ["present", "absent", "all"] for m in ["P", "R"]}


# ---------------------------------------------------------------- punctuation attached to words
def test_punctuation_attached_to_a_word_prevents_a_match(tmp_path):
    """Phrases are compared token by token after splitting on spaces, so 'networks.' is not 'networks'.
    This is why model outputs must be tokenised like the references (punctuation as separate tokens) before scoring."""
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural networks.")])
    assert at_m(sc)[("present", "R")] == 0.0
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural networks")])
    assert at_m(sc)[("present", "R")] == 1.0


def test_punctuation_as_separate_token_matches_tokenised_reference(tmp_path):
    src = "the il - <digit> pathway <eos> we study the il - <digit> pathway in t cells ."
    sc, _ = score_docs(tmp_path, [(src, "il - <digit> pathway;<peos>", "il - <digit> pathway")])
    assert at_m(sc)[("present", "P")] == 1.0 and at_m(sc)[("present", "R")] == 1.0
    sc, _ = score_docs(tmp_path, [(src, "il - <digit> pathway;<peos>", "il-<digit> pathway")])
    assert at_m(sc)[("present", "R")] == 0.0


# ---------------------------------------------------------------- the <peos> separator
def test_peos_separator_is_not_a_keyphrase(tmp_path):
    with_sep, n1 = score_docs(tmp_path, [(SRC, TGT, "neural networks;<peos>;deep learning")])
    without, n2 = score_docs(tmp_path, [(SRC, TGT, "neural networks;deep learning")])
    assert at_m(with_sep) == at_m(without)
    assert at_m(with_sep)[("all", "P")] == 1.0                 # 2 of 2 predictions correct, <peos> not counted
    assert int(n1["all"][0]) == 2 and int(n1["absent"][0]) == 1  # <peos> removed from the references too


def test_peos_glued_to_a_keyphrase_keeps_the_keyphrase(tmp_path):
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural networks;deep learning<peos>")])
    assert at_m(sc)[("absent", "R")] == 1.0
    assert NP.strip_peos(["a", "<peos>", "b"]) == ["a", "b"]
    assert NP.strip_peos(["a", "covid-<peos>"]) == ["a", "covid-"]


def test_present_absent_is_decided_on_the_source_not_on_the_peos_position(tmp_path):
    """A present phrase placed after <peos> in the prediction still counts as present."""
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "<peos>;neural networks")])
    assert at_m(sc)[("present", "R")] == 1.0 and at_m(sc)[("absent", "P")] == 0.0


# ---------------------------------------------------------------- empty sets
def test_empty_prediction_set_scores_zero(tmp_path):
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "")])
    assert all(v == 0.0 for v in at_m(sc).values())
    assert all(float(sc[(t, "5", m)][0]) == 0.0 for t in ["present", "absent", "all"] for m in ["P", "R"])


def test_document_without_absent_reference_counts_as_zero_in_the_absent_average(tmp_path):
    """No absent reference: absent P = R = 0 and the document stays in the macro average (it is not skipped)."""
    sc, n = score_docs(tmp_path, [(SRC, "neural networks;<peos>", "neural networks;deep learning"),
                                  (SRC, TGT, "neural networks;deep learning")])
    assert int(n["absent"][0]) == 0
    assert at_m(sc, 0)[("absent", "P")] == 0.0 and at_m(sc, 0)[("absent", "R")] == 0.0
    assert at_m(sc, 1)[("absent", "R")] == 1.0
    assert sc[("absent", "M", "R")].mean() == 0.5


def test_document_without_any_reference_gets_one_empty_absent_target(tmp_path):
    """Quirk of evaluate.py's target parsing: tgt '<peos>' leaves one empty string, which is counted as an absent
    target. It never matches, so all scores are 0 (the same as an empty reference set); it only changes target
    counts (e.g. SemEval-2010 has one such document: 8.25 absent keyphrases per document, 8.26 counted this way)."""
    sc, n = score_docs(tmp_path, [(SRC, "<peos>", "neural networks;deep learning")])
    assert int(n["absent"][0]) == 1 and int(n["present"][0]) == 0
    assert all(v == 0.0 for v in at_m(sc).values())


# ---------------------------------------------------------------- duplicates after stemming
def test_duplicate_predictions_after_stemming_are_counted_once(tmp_path):
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural network;neural networks")])
    assert at_m(sc)[("present", "P")] == 1.0          # 1 of 1 unique prediction, not 1 of 2


def test_duplicate_references_after_stemming_are_counted_once(tmp_path):
    sc, n = score_docs(tmp_path, [(SRC, "neural networks;neural network;<peos>;deep learning", "neural networks")])
    assert int(n["present"][0]) == 1
    assert at_m(sc)[("present", "R")] == 1.0


# ---------------------------------------------------------------- aggregation
def test_corpus_f1_is_f1_of_mean_precision_and_mean_recall(tmp_path):
    # doc 1: P = R = 1 (F1 1); doc 2: P = 1, R = 0.5 (F1 0.667) -> F1(mean P, mean R) = 0.857, mean F1 = 0.833
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural networks;deep learning"), (SRC, TGT, "neural networks")])
    p, r = sc[("all", "M", "P")].mean(), sc[("all", "M", "R")].mean()
    assert (p, r) == (1.0, 0.75)
    per_doc_f1 = PB.f1(sc[("all", "M", "P")], sc[("all", "M", "R")]).mean()
    assert float(PB.f1(p, r)) == pytest.approx(2 * p * r / (p + r))
    assert float(PB.f1(p, r)) != pytest.approx(float(per_doc_f1))


def test_f1_at_5_pads_short_prediction_lists(tmp_path):
    """With fewer than 5 predictions, P@5 divides by 5 (the DeepKPG convention used in the paper)."""
    sc, _ = score_docs(tmp_path, [(SRC, TGT, "neural networks")])
    assert float(sc[("all", "5", "P")][0]) == pytest.approx(1 / 5)
    assert float(sc[("all", "M", "P")][0]) == 1.0


def test_docscorer_matches_evaluate_main(tmp_path):
    """The per-document replica gives the same macro P/R as the evaluate_nopeos.py command line (evaluate.main)."""
    import re
    import subprocess
    docs = [(SRC, TGT, "neural networks;deep learning"), (SRC, TGT, "image tasks;deep nets;neural network"),
            (SRC, "neural networks;<peos>", ""), (SRC, TGT, "deep learning;<peos>;neural networks")]
    sc, _ = score_docs(tmp_path, docs)
    ev = os.path.join(REPO, "evaluation")
    subprocess.run([sys.executable, os.path.join(ev, "evaluate_nopeos.py"), "--src_file", str(tmp_path / "ref.json"),
                    "--pred_file", str(tmp_path / "hyp.txt"), "--file_prefix", str(tmp_path / "ev"), "--tgt_dir", str(tmp_path),
                    "--log_file", "t", "--k_list", "5", "M", "--evaluate_py", os.path.join(ev, "evaluate.py")],
                   check=True, capture_output=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    txt = (tmp_path / "results_log_t.txt").read_text()
    for tag in ["present", "absent", "all"]:
        for k in ["5", "M"]:
            m = re.search(rf"classification metrics {tag}@{k}=+Begin\n(?:#.*\n)?Micro:.*\nMacro:\tP@{k}=([\d.]+)\tR@{k}=([\d.]+)", txt)
            assert m, (tag, k)
            assert float(m.group(1)) == pytest.approx(sc[(tag, k, "P")].mean(), abs=1e-5)
            assert float(m.group(2)) == pytest.approx(sc[(tag, k, "R")].mean(), abs=1e-5)
