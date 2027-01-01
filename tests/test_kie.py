import math
import numpy as np
import random

import pytest
import torch
from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification

from kie.data import collate, encode
from kie.metric import decode, doc_counts, scores
from kie.model import consensus_loss, consensus_predict, extend_positions, view_logits
from kie.train import evaluate
from kie.views import VIEWS, build_view, line_view, recut

LABELS = ["O", "B-question", "I-question", "B-answer", "I-answer"]


class Tok:
    cls_token_id, pad_token_id, unk_token_id = 0, 1, 3

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [4 + ord(c) % 50 for c in text[:3]]}


def doc():
    w = lambda i, t, b: {"id": i, "text": t, "box": b}
    return {
        "uid": "x", "img": {"width": 500, "height": 1000, "fname": "x.png"},
        "document": [
            {"id": 0, "box": [10, 10, 90, 20], "words": [w(0, "Full", [10, 10, 48, 20]), w(1, "name", [52, 10, 90, 20])]},
            {"id": 1, "box": [200, 10, 240, 20], "words": [w(2, "Ann", [200, 10, 240, 20])]},
            {"id": 2, "box": [200, 30, 240, 40], "words": [w(3, "Lee", [200, 30, 240, 40])]},
        ],
        "label_entities": [
            {"entity_id": 0, "label": "question", "word_idx": [0, 1]},
            {"entity_id": 1, "label": "answer", "word_idx": [2, 3]},
        ],
    }


def tiny_model(max_pos=16):
    cfg = LayoutLMv3Config(vocab_size=60, hidden_size=24, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                           coordinate_size=4, shape_size=4, max_position_embeddings=max_pos, max_2d_position_embeddings=1024,
                           input_size=32, patch_size=16, num_labels=len(LABELS))
    return LayoutLMv3ForTokenClassification(cfg)


def item():
    return dict(encode(doc(), Tok(), LABELS, 64), image=torch.zeros(3, 32, 32))


def test_views_scale_and_line_grouping():
    d = doc()
    assert build_view(d, "segment")[0] == build_view(d, "segment")[1] == [20, 10, 180, 20]
    assert build_view(d, "word")[0] == [20, 10, 96, 20]
    # neighbours join; the far column and the next row do not
    lines = line_view(d)
    assert lines[0] == lines[1] == [10, 10, 90, 20]
    assert lines[2] != lines[0] and lines[3] == [200, 30, 240, 40]


def test_segment_free_views_ignore_segments():
    a, b = doc(), doc()
    for s in b["document"]:
        s["box"] = [0, 0, 500, 1000]
    for v in ("word", "line"):
        assert build_view(a, v) == build_view(b, v)


def test_noisy_view_is_seeded_and_valid():
    d = doc()
    assert build_view(d, "noisy", random.Random(1)) == build_view(d, "noisy", random.Random(1))
    assert build_view(d, "noisy", random.Random(1)) != build_view(d, "noisy", random.Random(2))
    for s in range(50):
        assert all(0 <= x0 <= x1 <= 1000 and 0 <= y0 <= y1 <= 1000 for x0, y0, x1, y1 in build_view(d, "noisy", random.Random(s)))


def test_encode_labels_round_trip():
    it = item()
    gold = decode([LABELS[y] for y in it["labels"][1:]], offset=1)
    assert gold == {("question", 1, 7), ("answer", 7, 13)}
    assert it["multi"] == {("answer", 7, 13)}


def test_decode_rules():
    assert decode(["I-a", "I-a", "O"]) == {("a", 0, 2)}
    assert decode(["B-a", "B-a"]) == {("a", 0, 1), ("a", 1, 2)}
    assert decode(["B-a", "I-b"]) == {("a", 0, 1), ("b", 1, 2)}


def test_scores():
    gold = {("a", 0, 1), ("a", 1, 2)}
    assert scores([doc_counts(gold, gold, gold)])["f1"] == 100
    assert scores([doc_counts({("a", 0, 1), ("a", 5, 6)}, gold, set())])["f1"] == pytest.approx(50)
    assert scores([doc_counts(set(), gold)])["f1"] == 0


def test_consensus_loss():
    y = torch.tensor([[-100, 0, 1]])
    a = torch.randn(1, 1, 3, 5)
    _, _, js = consensus_loss(torch.cat([a, a]), y, 1.0)
    assert js.abs() < 1e-6
    far = torch.zeros(2, 1, 3, 5)
    far[0, ..., 0] = far[1, ..., 1] = 50
    total, ce, js = consensus_loss(far, y, 2.0)
    assert js == pytest.approx(math.log(2), abs=1e-4) and total == pytest.approx((ce + 2 * js).item())
    far[:, :, 0] = torch.randn(2, 1, 5) * 9  # ignored position
    assert consensus_loss(far, y, 2.0)[0] == pytest.approx(total.item())


def test_consensus_predict_follows_confident_view():
    x = torch.zeros(2, 1, 1, 3)
    x[0, ..., 1], x[1, ..., 2] = 5.0, 0.5
    assert consensus_predict(x).item() == 1


def test_padding_and_views_do_not_leak():
    torch.manual_seed(0)
    m, it = tiny_model().eval(), item()
    long = dict(it, ids=it["ids"], labels=it["labels"])
    short = dict(it, ids=it["ids"][:7], word_of=it["word_of"][:7], labels=it["labels"][:7])
    with torch.no_grad():
        both = view_logits(m, collate([long, short], ["segment", "word"], 1))
        alone = view_logits(m, collate([short], ["word"], 1))
    assert both.shape == (2, 2, 13, len(LABELS))
    assert torch.allclose(both[1, 1, :7], alone[0, 0], atol=1e-5)
    assert not torch.allclose(both[0, 0], both[1, 0], atol=1e-3)


def test_extend_positions_keeps_old_outputs():
    torch.manual_seed(0)
    m, b = tiny_model().eval(), collate([item()], ["segment"], 1)
    with torch.no_grad():
        before = view_logits(m, b)
        extend_positions(m, 40)
        assert torch.allclose(before, view_logits(m, b), atol=1e-6)
        long = item()
        long["ids"], long["word_of"], long["labels"] = [long[k] * 3 for k in ("ids", "word_of", "labels")]
        assert view_logits(m, collate([long], ["segment"], 1)).shape[2] == 39


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_one_step_gives_gradients(lam):
    m, b = tiny_model(), collate([item()] * 2, list(VIEWS[:2]), 1)
    consensus_loss(view_logits(m, b), b["labels"], lam)[0].backward()
    assert m.classifier.weight.grad is not None if hasattr(m.classifier, "weight") else True
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.layoutlmv3.parameters())


def test_recut_control_matches_counts_and_ignores_labels():
    d, other = doc(), doc()
    other["label_entities"] = []
    old = [False, True, True]  # segment boundaries of doc()
    for s in range(30):
        a, b = recut(d, random.Random(s), True), recut(d, random.Random(s), False)
        for new in (a, b):
            assert new[1]  # the far column can never merge
        count = lambda new: (sum(n and not o for n, o in zip(new, old)), sum(o and not n for n, o in zip(new, old)))
        assert count(a) == count(b)
    assert {tuple(recut(d, random.Random(s), True)) for s in range(30)} == {(x, True, y) for x in (False, True) for y in (False, True)}
    assert recut(other, random.Random(0), True) == old


def test_views_built_from_labels_cannot_be_tested_on():
    with pytest.raises(ValueError):
        evaluate(tiny_model(), [], LABELS, 1, torch.device("cpu"), settings=["segment+boundary"])


def test_folds_cover_every_page_once():
    from kie.data import fold_split
    docs = [{"uid": str(i)} for i in range(13)]
    held = [d["uid"] for k in range(5) for d in fold_split(docs, k)[1]]
    assert sorted(held) == sorted(d["uid"] for d in docs)
    train, dev = fold_split(docs, 2)
    assert len(train) + len(dev) == 13 and not {d["uid"] for d in train} & {d["uid"] for d in dev}


def test_cross_segment_precision_counts_predictions():
    gold = {("answer", 0, 3)}
    pred = {("answer", 0, 3), ("answer", 3, 6), ("question", 6, 7)}
    c = doc_counts(pred, gold, gold, seg=[0, 0, 1, 1, 1, 2, 2])
    assert c["multi_pred"] == 2 and c["multi_tp"] == 1
    s = scores([c])
    assert s["cross_segment_precision"] == 50 and s["cross_segment_recall"] == 100


def test_merged_folds_keep_noise_draws_aligned():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from summarize import merge_folds
    c = lambda page, draw: {"tp": page, "pred": draw, "gold": 1, "multi_tp": 0, "multi_gold": 0}
    fold = lambda pages: {"uids": pages, "counts": {"noisy": [c(p, d) for d in (0, 1) for p in pages]}}
    r = merge_folds({"seed0_fold0": fold([1, 2]), "seed0_fold1": fold([3])})["seed0"]
    assert r["uids"] == [1, 2, 3]
    assert [(x["tp"], x["pred"]) for x in r["counts"]["noisy"]] == [(1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (3, 1)]


def test_single_error_views():
    d = doc()
    seg = build_view(d, "segment")
    jitter = build_view(d, "jitter", random.Random(0))
    assert jitter[0] == jitter[1] and jitter != seg  # moved, never cut
    merged = [build_view(d, "merge", random.Random(i)) for i in range(20)]
    assert any(m[2] == m[3] for m in merged) and any(m[2] != m[3] for m in merged)
    assert all(m[0] == m[1] for m in merged)
    with pytest.raises(ValueError):
        build_view(d, "ocr")


def test_error_report_kinds_and_repair():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from error_report import kind_of, repair
    pred = {("a", 0, 2), ("a", 2, 4), ("q", 5, 6), ("a", 7, 9)}
    assert kind_of(("a", 0, 4), pred) == "split"
    assert kind_of(("a", 5, 6), pred) == "type"
    assert kind_of(("a", 7, 8), pred) == "merged"
    assert kind_of(("a", 8, 10), pred) == "overlap"
    assert kind_of(("a", 10, 11), pred) == "missed"
    assert repair({("a", 0, 4)}, pred, "split") == {("a", 0, 4), ("q", 5, 6), ("a", 7, 9)}


def test_mean_field_lets_a_sure_child_fix_its_parent():
    from kie.links import compatibility, mean_field
    # types: 0 question, 1 answer, 2 O; every answer hangs on a question
    compat = compatibility([{"kind": [0, 1] * 50, "parents": [[-1], [0]] * 50}], 3)
    unary = torch.tensor([[0.45, 0.55, 0.01], [0.01, 0.98, 0.01]]).log()
    parent = torch.tensor([[-1e4, 0.0, 5.0], [5.0, -1e4, 0.0]])
    assert mean_field(unary, parent, compat, 0.0).argmax(1).tolist() == [1, 1]
    assert mean_field(unary, parent, compat, 1.0).argmax(1).tolist() == [0, 1]


def test_link_targets_and_loss():
    from kie.links import LinkHead, link_loss
    d = dict(doc(), label_linkings=[[0, 1]])
    d["document"].append({"id": 3, "box": [10, 50, 40, 60], "words": [{"id": 4, "text": "x", "box": [10, 50, 40, 60]}]})
    it = encode(d, Tok(), LABELS, 64)
    t = it["links"]
    assert t["kind"] == [0, 1, 2] and t["parents"] == [[-1], [0], [-1]]
    head, n = LinkHead(8, 3), len(it["ids"])
    kind, parent = head(torch.randn(n, 8), torch.randint(0, 1000, (n, 4)), t["spans"])
    assert kind.shape == (3, 3) and parent.shape == (3, 4)
    loss = link_loss(kind, parent, t)
    loss.backward()
    assert torch.isfinite(loss) and head.pair.grad.abs().sum() > 0


def test_error_report_repeated_errors():
    import sys
    sys.path.insert(0, "scripts")
    from error_report import repeated
    gold = {("question", 1, 3), ("answer", 4, 6)}
    rep, same = repeated({"p": [(gold, {("answer", 1, 3), ("answer", 4, 6)}), (gold, {("answer", 1, 3)})]})
    assert rep["type"] == [1, 1] and rep["missed"] == [0, 1]
    assert same == [("p", "question", 1, 3, "answer")]


def test_gold_links_as_upper_bound():
    from kie.links import gold_parent_logits, link_accuracy
    # gold: 0 question, 1 its answer, 2 an O span; the question is cut short in the prediction
    target = {"spans": [(1, 4), (4, 6), (8, 9)], "kind": [0, 1, 2], "parents": [[-1], [0], [-1]]}
    pos = [(1, 3), (4, 6), (8, 9)]
    pred = torch.tensor([[-1e4, 3.0, 0.0, 1.0], [0.0, -1e4, 0.0, 2.0], [0.0, 1.0, -1e4, 0.0]])
    g = gold_parent_logits(pred, pos, target, 2)
    assert g.argmax(1).tolist() == [3, 0, 1]
    g = gold_parent_logits(pred, pos, target, 2, root=False)
    assert g.argmax(1).tolist() == [1, 0, 1]
    assert link_accuracy(pred, pos, target, 2) == [0, 1, 0, 0]


def test_link_weight_is_chosen_on_other_folds():
    import sys
    sys.path.insert(0, "scripts")
    from summarize import choose_beta
    c = lambda tp: [{"tp": tp, "pred": 10, "gold": 10}]
    fold = lambda x, y: {"counts": {"segment|0": c(x), "segment|0.5": c(0), "segment|1": c(y), "segment|2": c(0)}}
    runs = {"seed0_fold0": fold(9, 1), "seed0_fold1": fold(2, 8)}
    choose_beta(runs)
    assert runs["seed0_fold0"]["counts"]["segment|chosen"] == c(1)  # fold 1 prefers weight 1
    assert runs["seed0_fold1"]["counts"]["segment|chosen"] == c(2)


def test_layout_path_repairs_a_cut_inside_a_box():
    from kie.paths import best_path, to_tokens, transitions
    # labels: 0 O, 1 B, 2 I; an entity always fills its box
    layout, chain = transitions([([1, 2, 2, 1, 2, 1], [False, True, True, False, True, False])] * 20, 3)
    logp = torch.tensor([[0.02, 0.96, 0.02], [0.02, 0.58, 0.40], [0.02, 0.58, 0.40]]).log()
    assert best_path(logp, [False, True, False], layout) == [1, 2, 1]
    assert best_path(logp, [False, False, False], torch.zeros(2, 3, 3)) == logp.argmax(1).tolist()
    assert chain[0].equal(chain[1]) and not layout[0].equal(layout[1])
    assert to_tokens([1, 0, 2], [1, 3, 4], 6) == [0, 1, 2, 0, 2, 2]


def test_channel_copies_the_engine():
    from kie.channel import Channel
    # words 10 high; the engine joins gaps of 2 and cuts gaps of 40, and its boxes are 1 wider on the right
    words = [[0, 0, 20, 10], [22, 0, 40, 10], [80, 0, 100, 10]]
    engine = [[0, 0, 41, 10], [0, 0, 41, 10], [80, 0, 101, 10]]
    ch = Channel([(words, engine)] * 50, spread=0)
    out = [ch.sample(words, random.Random(i)) for i in range(50)]
    assert sum(o[0] == o[1] for o in out) > 40 and sum(o[1] == o[2] for o in out) < 10
    assert max(o[2][2] for o in out) >= 101


@pytest.mark.parametrize("kind", ["lilt", "layoutlm"])
def test_other_models_take_long_pages(kind):
    from transformers import AutoConfig, AutoModelForTokenClassification
    torch.manual_seed(0)
    size = {"max_position_embeddings": 16, "vocab_size": 60, "hidden_size": 48, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 16, "num_labels": 5, "pad_token_id": 1 if kind == "lilt" else 0}
    m = AutoModelForTokenClassification.from_config(AutoConfig.for_model(kind, **size)).eval()
    b = collate([item()], ["segment", "word"], 1)
    with torch.no_grad():
        before = view_logits(m, b)
        extend_positions(m, 40)
        assert torch.allclose(before, view_logits(m, b), atol=1e-6)
        long = item()
        long["ids"], long["word_of"], long["labels"] = [long[k] * 3 for k in ("ids", "word_of", "labels")]
        assert view_logits(m, collate([long], ["segment"], 1)).shape[2] == 39


def test_group_view_keeps_the_grouping_and_repairs_the_boxes():
    d = doc()
    own = build_view(d, "word")
    raw = [w["box"] for g in d["document"] for w in g["words"]]
    shifted = [1, 1, 99, 30]
    d["ocr_boxes"] = {"ocr": [shifted, shifted] + raw[2:]}
    got = build_view(d, "ocr_group")
    assert got[2:] == own[2:] and got[0] == got[1]
    assert got[0] == [f(a, b) for f, a, b in zip((min, min, max, max), own[0], own[1])]


def test_cut_view_uses_no_annotation_and_keeps_words_covered():
    d = doc()
    raw = [w["box"] for g in d["document"] for w in g["words"]]
    line = [min(b[0] for b in raw[:2]), min(b[1] for b in raw[:2]), max(b[2] for b in raw[:2]), max(b[3] for b in raw[:2])]
    d["ocr_boxes"] = {"ocr": [line, line] + raw[2:]}
    other = {**d, "label_entities": [], "document": [{"id": i, "box": b, "words": [w]} for i, (b, w) in
                                                     enumerate(zip(raw, [w for g in d["document"] for w in g["words"]]))]}
    seen = set()
    for s in range(30):
        got = build_view(d, "ocr_cut", random.Random(s))
        assert got == build_view(other, "ocr_cut", random.Random(s))
        assert all(o[0] <= w[0] and w[2] <= o[2] for o, w in zip(got, build_view(d, "word")))
        seen.add(got[0] == got[1])
    assert seen == {True, False}


def test_agreement_scores():
    import numpy as np
    from scripts.agreement import aurc, fit_logistic, page_risk, threshold
    right = np.array([True, True, False, False])
    assert aurc(np.array([4., 3, 2, 1]), right) < aurc(np.array([1., 2, 3, 4]), right)
    x = np.random.default_rng(0).normal(size=(400, 2))
    f = fit_logistic(x, (x[:, 0] > 0).astype(float))
    assert np.mean((f(x) > 0) == (x[:, 0] > 0)) > 0.95
    # 99 pages of two entities, one wrong with a low score: at 10% nine wrong ones may be accepted
    score, page = np.r_[np.ones(99) * 5, np.arange(99) / 99], np.r_[np.arange(99), np.arange(99)]
    wrong = np.r_[np.zeros(99, bool), np.ones(99, bool)]
    t = threshold(score, wrong, page, 0.10)
    assert 0.05 < page_risk(score, wrong, page, t) <= 0.10
    assert threshold(score, wrong, page, 0.001) == np.inf


def test_line_is_split_in_proportion_to_word_length():
    from scripts.make_ocr_boxes import share, split_line
    assert split_line([0, 0, 60, 10], [2, 3]) == [[0, 0, 20, 10], [30, 0, 60, 10]]
    assert share([0, 0, 10, 10], [5, 0, 7, 10]) == 1 and share([0, 0, 10, 10], [20, 0, 30, 10]) == 0


def test_label_fractions_are_nested():
    from kie.data import label_split
    docs = [{"uid": str(i)} for i in range(40)]
    small, rest = label_split(docs, 0.1, 3)
    large, _ = label_split(docs, 0.5, 3)
    ids = lambda x: {d["uid"] for d in x}
    assert len(small) == 4 and ids(small) < ids(large) and not ids(small) & ids(rest) and len(small) + len(rest) == 40


def test_pseudo_label_scores():
    import numpy as np
    from scripts.pseudo_labels import boundary, types
    # labels O, B-q, I-q, B-a, I-a: words 0-1 are one entity of type q, word 2 is outside
    p = np.array([[.1, .8, 0, .1, 0], [.1, 0, .9, 0, 0], [.7, .1, .1, .1, 0]])
    assert boundary(p, 0, 2) == pytest.approx(.9 * .9 * .9)
    assert types(p, 0, 2)[0] > 0.99


def test_allowed_sets():
    from kie.semi import allowed_labels, allowed_loss, word_sets_to_tokens
    assert allowed_labels("B", None, 5) == [False, True, False, True, False]
    assert allowed_labels(None, 1, 5) == [False, False, False, True, True]
    assert allowed_labels("O", None, 5) == [True, False, False, False, False]
    assert allowed_labels("I", 0, 5) == [False, False, True, False, False]
    sets = word_sets_to_tokens([allowed_labels("B", 0, 5), allowed_labels("O", None, 5)], [-1, 0, 0, 1])
    assert sets[0] == [True] * 5 and sets[1] == [False, True, False, False, False]
    assert sets[2] == [False, False, True, False, False] and sets[3] == [True] + [False] * 4
    logits, valid = torch.zeros(1, 2, 5), torch.tensor([[True, True]])
    free, half = [True] * 5, [False, True, False, True, False]
    assert allowed_loss(logits, torch.tensor([[free, free]]), valid) < 1e-6
    assert abs(allowed_loss(logits, torch.tensor([[half, free]]), valid) - math.log(2.5) / 2) < 1e-6


@pytest.mark.parametrize("method", ["fixmatch", "freematch", "crmsp", "simmatch"])
def test_online_methods_give_gradients(method):
    from kie.semi import SelfTraining
    torch.manual_seed(0)
    m = SelfTraining(method, 5, 8)
    weak, valid = torch.randn(2, 6, 5) * 9, torch.ones(2, 6, dtype=torch.bool)
    strong, states = torch.randn(2, 6, 5, requires_grad=True), torch.randn(2, 6, 8, requires_grad=True)
    if method in ("crmsp", "simmatch"):
        m.remember(weak, states.detach(), torch.arange(12).view(2, 6) % 5)
    loss, kept = m(weak, strong, valid, states.detach(), states)
    loss.backward()
    assert torch.isfinite(loss) and 0 <= kept <= 1 and strong.grad.abs().sum() > 0
    assert method not in ("crmsp", "simmatch") or states.grad.abs().sum() > 0


def test_word_sets_from_votes():
    from scripts.make_sets import word_sets
    names = ["O", "B-Q", "I-Q", "B-A", "I-A"]
    p = np.full((3, 5), 0.0025)
    p[0, 1] = p[1, 2] = p[2, 0] = 0.99
    y = [1, 2, 0]
    both = word_sets(y, names, [p], [p], 0.9, 0.9)
    assert both.tolist() == [[False, True, False, False, False], [False, False, True, False, False], [True, False, False, False, False]]
    unsure = np.full((3, 5), 0.2)
    only_boundary = word_sets(y, names, [p], [unsure], 0.9, 0.9)
    assert only_boundary[0].tolist() == [False, True, False, True, False] and only_boundary[1].tolist() == [False, False, True, False, True]
    only_type = word_sets(y, names, [unsure], [p], 0.9, 0.9)
    assert only_type[0].tolist() == [False, True, True, False, False] and only_type[2].all()


def test_probe_view_moves_edges():
    box = lambda i: [10 * i, 0, 10 * i + 9, 10]
    doc = {"uid": "x", "document": [{"box": [0, 0, 59, 10], "words": [{"id": i, "box": box(i), "text": "a"} for i in range(6)]}],
           "ocr_boxes": {"ocr": [[0, 0, 39, 10]] * 4 + [[40, 0, 59, 10]] * 2}, "found": [(0, 4), (4, 6)]}
    edges = lambda v: [i for i in range(1, 6) if v[i] != v[i - 1]]
    from kie.views import ocr_view, probe_view
    assert edges(ocr_view(doc)) == [4]
    assert edges(probe_view(dict(doc, probe=1))) == []  # the edge between the two entities is gone
    assert edges(probe_view(dict(doc, probe=0))) == [4]
    assert edges(probe_view(dict(doc, probe=2))) == [2, 4, 5]


def test_seen_sets():
    from scripts.make_sets import seen_sets
    assert seen_sets([[1, 2], [1, 0]], ["O", "B-Q", "I-Q"]).tolist() == [[False, True, False], [True, False, True]]


def test_logistic_mix_uses_other_pages():
    from scripts.filters import mix
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.5
    x = np.c_[y + rng.normal(0, 0.5, 400), rng.normal(size=400)]
    score = mix(x, y, np.arange(400) // 10)
    assert score[y].mean() > score[~y].mean() + 1
    noise = mix(rng.normal(size=(400, 2)), y, np.arange(400) // 10)
    assert abs(noise[y].mean() - noise[~y].mean()) < 0.2


def swap_doc(uid, n, y0=10):
    words = [{"id": i, "text": f"{uid}{i}", "box": [10, y0 + 20 * i, 60, y0 + 20 * i + 10]} for i in range(n)]
    return {"uid": uid, "img": {"fname": f"{uid}.png", "width": 100, "height": 20 * n + 20}, "ocr_boxes": {"ocr": [w["box"] for w in words]},
            "document": [{"box": w["box"], "words": [w]} for w in words],
            "label_entities": [{"label": "key", "word_idx": [1, 2]}]}


def test_swap_replaces_doubtful_bands_only(tmp_path):
    from PIL import Image
    from kie.swap import Page, gold_labels, gold_page, swap
    labels = ["O", "B-key", "I-key"]
    a, b = swap_doc("a", 6), swap_doc("b", 8)
    for d, c in ((a, "red"), (b, "blue")):
        Image.new("RGB", (100, d["img"]["height"]), c).save(tmp_path / d["img"]["fname"])
    donor = gold_page(tmp_path, b, labels)
    assert len(donor.doubt) == 7 and donor.band[1] == donor.band[2]  # an entity is never cut
    allowed = np.eye(3, dtype=bool)[gold_labels(a, labels)]
    allowed[4] = True
    page = Page(tmp_path, a, allowed, gold_labels(a, labels), labels)
    doc, sets, image = swap(page, [donor], 0.2, "doubt", random.Random(0))
    text = [w["text"] for s in doc["document"] for w in s["words"]]
    assert "a4" not in text and [t for t in text if t[0] == "a"] == ["a0", "a1", "a2", "a3", "a5"]
    assert len([t for t in text if t[0] == "b"]) in (1, 2) and (sets.sum(1) == 1).all() and len(sets) == len(text)
    boxes = np.array([s["box"] for s in doc["document"]])
    assert (np.diff(boxes[:, 1]) > 0).all() and boxes.max() <= doc["img"]["height"]
    i = next(k for k, t in enumerate(text) if t[0] == "b")
    r, _, blue = image.getpixel((5, int(boxes[i, [1, 3]].mean() / doc["img"]["width"] * image.width)))
    assert blue > 200 > r
    same, _, _ = swap(page, [donor], 0.0, "doubt", random.Random(0))
    assert np.allclose([s["box"] for s in same["document"]], page.boxes) and same["img"]["height"] == a["img"]["height"]


def test_marginal_labels_average_over_groupings():
    from scripts.make_sets import marginal_labels, marginal_views
    table = np.zeros((3, 3), "float32")
    table[0, 2] = -9  # I never follows O
    one = np.array([[.5, .4, .1], [.45, .1, .45]])
    two = np.array([[.1, .8, .1], [.3, .1, .6]])
    assert marginal_labels([one], table).tolist() == [0, 0]
    assert marginal_labels([one, two, two], table).tolist() == [1, 2]
    saved = {("ocr", 0): 1, ("ocr_cut", 0): 2, ("ocr_cut", 1): 3}
    assert marginal_views(lambda m, s, v: saved[v]) == [1, 2, 3]


def test_soft_targets_follow_the_words():
    from kie.semi import soft_loss, soft_tokens
    q = torch.tensor([[.2, .5, .3], [1., 0, 0]])
    t = soft_tokens(q, [-1, 0, 0, 1])
    assert t[0].sum() == 0 and torch.allclose(t[1], q[0])
    assert torch.allclose(t[2], torch.tensor([.2, 0, .8])) and torch.allclose(t[3], q[1])
    good = soft_loss((t + 1e-9).log(), t, torch.tensor([False, True, True, True]))
    assert good < soft_loss(torch.zeros(4, 3), t, torch.tensor([False, True, True, True]))


def test_cut_views_exist_for_segments_and_words():
    from kie.views import _BUILDERS, VIEWS
    assert {"segment_cut", "word_cut"} <= set(VIEWS) <= set(_BUILDERS)


def test_regroup_rules_choose_the_right_gaps():
    from kie.regroup import RULES, gaps
    # O, B, I, B, unsure between I and O
    p = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [.5, 0, .5]], float)
    inside, border = gaps(p)
    assert inside.tolist() == [0, 0, 1, 0, .5] and border[1] == 1 and border[3] == 1 and border[4] == .5
    draw = lambda name, edges: set().union(*(RULES[name](p, edges, random.Random(s), 2) for s in range(40)))
    wrong = [False, False, True, False, False]
    assert {1, 2, 3} <= draw("post", wrong) and not draw("post", [False, True, False, True, True]) & {1, 2, 3}
    assert draw("unsure", wrong) == {4}
    assert draw("against", wrong) == set() and {1, 2, 3} <= draw("against", [False, True, False, True, True])


def test_several_boxes_in_one_pass():
    import copy
    from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification
    from kie.model import several_boxes, view_logits
    torch.manual_seed(0)
    c = LayoutLMv3Config(vocab_size=50, hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, coordinate_size=8,
                         shape_size=8, input_size=32, patch_size=16, num_labels=3, has_relative_attention_bias=True, has_spatial_attention_bias=True)
    plain = LayoutLMv3ForTokenClassification(c).eval()
    lo, size = torch.randint(0, 500, (2, 3, 6, 2)), torch.randint(1, 400, (2, 3, 6, 2))
    box = torch.cat([lo, lo + size], -1)
    batch = {"input_ids": torch.randint(3, 50, (3, 6)), "attention_mask": torch.ones(3, 6, dtype=torch.long),
             "pixel_values": torch.randn(3, 3, 32, 32), "bbox": box}
    want = view_logits(plain, batch)
    for learn in (False, True):
        model = several_boxes(copy.deepcopy(plain), learn)
        assert torch.allclose(view_logits(model, batch), want, atol=1e-5)
        same = batch | {"groups": box.unsqueeze(3).expand(-1, -1, -1, 4, -1)}
        assert torch.allclose(view_logits(model, same), want, atol=1e-5)
        mixed = batch | {"groups": torch.stack([box, box.flip(2).clone()], 3)}
        got = view_logits(model, mixed)
        assert not torch.allclose(got, want, atol=1e-3)
        twin = copy.deepcopy(model)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        assert torch.allclose(view_logits(twin, mixed), got, atol=1e-5)  # a copy does not use the tables of the original
