"""Train on one or more layout views, then test on every view.

There is no checkpoint selection: the weights after the last step are tested.
Tune with --holdout N, which tests on N pages taken from the training set.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .channel import Channel
from .data import boxes_for, collate, encode, fold_split, holdout_split, image_tensor, label_list, label_split, load_docs, load_image
from .metric import decode, doc_counts, scores
from .links import LinkHead, bio_evidence, compatibility, gold_parent_logits, link_accuracy, link_loss, mean_field
from .model import build_model, consensus_loss, consensus_predict, view_logits
from .paths import best_path, to_tokens, transitions, words_of
from .regroup import RULES
from .semi import MEMORY, METHODS, SelfTraining, allowed_loss, mask_words, soft_loss, soft_tokens, word_sets_to_tokens
from .swap import Page, gold_page, swapped_item
from .views import RANDOM_VIEWS, TRAIN_ONLY_VIEWS, VIEWS, word_view

# "a+b" means the views are combined by consensus_predict.
EVAL_SETTINGS = ("segment", "word", "line", "noisy", "word+line", "segment+word", "segment+word+line")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ROOR-Datasets/data")
    p.add_argument("--model", default="microsoft/layoutlmv3-base")
    p.add_argument("--out", required=True)
    p.add_argument("--train_views", default="segment", help="comma list; repeat a view for the R-Drop control")
    p.add_argument("--channel_from", default="ocr", choices=("ocr", "paddle"), help="engine that the channel view copies")
    p.add_argument("--sample_one", action="store_true", help="draw one view per page and step (augmentation control)")
    p.add_argument("--lam", type=float, default=0.0, help="weight of the consistency term")
    p.add_argument("--link", type=float, default=0.0, help="weight of the type and link loss (kie/links.py)")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--holdout", type=int, default=0)
    p.add_argument("--fold", type=int, choices=range(5), help="hold out fold K of 5 inside the training set")
    p.add_argument("--label_frac", type=float, default=1.0, help="train on this part of the training pages only")
    p.add_argument("--semi", choices=METHODS, help="learn from the other training pages (kie/semi.py)")
    p.add_argument("--pseudo", help="folder tree of label sets for --semi pseudo; {fold} is replaced")
    p.add_argument("--semi_views", default="ocr,ocr_cut", help="weak and strong view of the pages without labels")
    p.add_argument("--lam_u", type=float, default=1.0, help="weight of the loss on pages without labels")
    p.add_argument("--start_u", type=int, default=0, help="first step that uses the pages without labels")
    p.add_argument("--ema", type=float, default=0.0, help="decay of an averaged model: the teacher of --semi and the model that is tested")
    p.add_argument("--swap", type=float, default=0.0, help="share of the bands of a page that labelled bands replace (kie/swap.py)")
    p.add_argument("--swap_by", default="doubt", choices=("doubt", "random"), help="which bands go")
    p.add_argument("--swap_judge", help="label sets that decide which bands are in doubt, if not those of --pseudo")
    p.add_argument("--swap_into", default="pseudo", choices=("pseudo", "labelled"),
                   help="labelled: the other way round, trusted bands of the pages without labels go into the labelled pages")
    p.add_argument("--swap_prob", type=float, default=1.0, help="share of the pages in a batch that get swaps")
    p.add_argument("--unlabelled_eval", default="", help="comma list of views to predict on the other training pages (with --save_probs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="use only the first N train and test pages (smoke test)")
    p.add_argument("--eval", default=",".join(EVAL_SETTINGS), help="comma list of test views; a+b combines views")
    p.add_argument("--learn_boxes", action="store_true", help="learn the weight of each box where a word has several (pool views)")
    p.add_argument("--mean_eval", default="", help="comma list of views whose predictions are averaged over recuts, and over dropout")
    p.add_argument("--mean_kinds", default="cut,drop", help="what varies between the passes: cut, cut10, cut50 (rates), drop")
    p.add_argument("--soft", action="store_true", help="--semi pseudo learns the mean probabilities in the label sets, not the sets")
    p.add_argument("--noise_draws", type=int, default=5)
    p.add_argument("--paths", action="store_true", help="also decode over words (kie/paths.py): view@word, @chain, @layout")
    p.add_argument("--save_spans", action="store_true", help="keep predicted entities, for scripts/error_report.py")
    p.add_argument("--save_probs", action="store_true", help="keep word log-probabilities, for scripts/agreement.py (needs --paths)")
    p.add_argument("--save_model", action="store_true")
    a = p.parse_args(argv)
    a.train_views = a.train_views.split(",")
    unknown = (set(a.train_views) | set(a.eval.replace("+", ",").split(","))) - set(VIEWS)
    if unknown:
        p.error(f"unknown views: {sorted(unknown)}")
    if a.holdout and a.fold is not None:
        p.error("use --holdout or --fold, not both")
    if a.semi and a.label_frac >= 1:
        p.error("--semi needs --label_frac below 1")
    if (a.semi == "pseudo") != bool(a.pseudo):
        p.error("--semi pseudo and --pseudo go together")
    if a.swap and a.semi not in ("pseudo", "labelled"):
        p.error("--swap needs --semi pseudo or labelled")
    if a.lam and (a.sample_one or len(a.train_views) < 2):
        p.error("--lam needs at least two views in the same step")
    return a


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def amp_dtype(device):
    """bfloat16 where the GPU has it, else float16 (Kaggle's T4 and P100)."""
    if device.type != "cuda":
        return None
    # Ampere is the first generation with native bfloat16; older cards only emulate it.
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def autocast(device):
    dtype = amp_dtype(device)
    return torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)


@torch.no_grad()
def evaluate(model, items, labels, pad_id, device, settings=EVAL_SETTINGS, noise_draws=5, spans=None, train=None, probs=None):
    """Return {setting: [per-page counts]}. Noisy settings are pooled over draws.

    With training pages in `train`, every single view v gets three more settings:
    v@word (label of the first token of each word), v@chain (best path with transitions that
    ignore the layout) and v@layout (transitions that know which words share a box).

    A dict given as `probs` collects, for every page, single view and draw, the log-probabilities of
    the first token of each word and the @chain labels, under "page|view|draw|p" and "...|y".

    ocr_probe (see kie/views.py) needs @chain entities found on "ocr", so ocr must come first in
    `settings`. ocr_drop is ocr with dropout left on, ocr_drop20 and ocr_drop30 with that rate in percent.

    A dict given as `spans` collects the predicted entities of every page and setting.
    """
    model.eval()
    out = {}
    for setting in settings:
        views, counts = setting.split("+"), []
        if set(views) & set(TRAIN_ONLY_VIEWS):
            raise ValueError(f"{setting}: a view built from labels cannot be tested on")
        tables = None
        if train and len(views) == 1:
            rng = random.Random(999)
            stats = []
            for it in train:
                first, same = words_of(it, boxes_for(it, "ocr" if setting.startswith(("ocr_probe", "ocr_drop")) else setting, rng))
                stats.append(([it["labels"][i] for i in first], same))
            tables = [t.double() for t in transitions(stats, len(labels))]
            if probs is not None:
                probs[f"{setting}|table"] = tables[1][0].numpy().astype("float32")
        rates = {m: m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)}
        if setting.startswith("ocr_drop") and setting != "ocr_drop":
            for m in rates:
                m.p = int(setting[len("ocr_drop"):]) / 100
        for draw in range(noise_draws if set(views) & set(RANDOM_VIEWS) else 1):
            rng = random.Random(1000 + draw)
            model.train(setting.startswith("ocr_drop"))
            for it in items:
                it["doc"]["probe"] = draw
                batch = to_device(collate([it], views, pad_id, rng), device)
                with autocast(device):
                    logits = view_logits(model, batch)
                pred = consensus_predict(logits)[0].tolist()
                n = len(it["ids"])
                gold = decode([labels[y] for y in it["labels"][1:n]], offset=1)
                found = decode([labels[y] for y in pred[1:n]], offset=1)
                counts.append(doc_counts(found, gold, it["multi"], it["seg"]))
                if spans is not None:
                    spans.setdefault(setting, []).append(sorted(found))
                if tables:
                    first, same = words_of(it, batch["bbox"][0, 0].tolist())
                    logp = logits[0, 0].float().log_softmax(-1)[first].double().cpu()
                    paths = {"word": logp.argmax(1).tolist(), "chain": best_path(logp, same, tables[1]),
                             "layout": best_path(logp, same, tables[0])}
                    if probs is not None:
                        key = f"{it['doc']['uid']}|{setting}|{draw}"
                        probs[key + "|p"], probs[key + "|y"] = logp.numpy().astype("float32"), np.array(paths["chain"], "int8")
                        probs[f"{it['doc']['uid']}|gold"] = np.array([it["labels"][i] for i in first], "int8")
                    if setting == "ocr":
                        it["doc"]["found"] = [(a, b) for _, a, b in decode([labels[k] for k in paths["chain"]])]
                    for name, y in paths.items():
                        found = decode([labels[k] for k in to_tokens(y, first, n)[1:]], offset=1)
                        out.setdefault(f"{setting}@{name}", []).append(doc_counts(found, gold, it["multi"], it["seg"]))
                        if spans is not None:
                            spans.setdefault(f"{setting}@{name}", []).append(sorted(found))
        for m, rate in rates.items():
            m.p = rate
        out[setting] = counts
    model.eval()
    return out


MEAN_SIZES = (1, 3, 5, 20)


@torch.no_grad()
def evaluate_mean(model, items, labels, pad_id, device, train, views, kinds=("cut", "drop")):
    """One prediction per page from the mean probability over several passes of the same model.

    "v:cut5@chain" averages the boxes of view v and 4 random recuts of them ("v:cut10x5": rate 10%); "v:drop5@chain" keeps the
    boxes and averages a plain pass and 4 passes with dropout. "sure" weights random recuts by how sure
    each pass is of a word; "post", "unsure" and "against" choose the cuts from the passes so far
    (kie/regroup.py). Nothing but the boxes of v is used.
    """
    out, rng = {}, random.Random(999)
    for view in views:
        stats = []
        for it in train:
            first, same = words_of(it, boxes_for(it, view, rng))
            stats.append(([it["labels"][i] for i in first], same))
        table = transitions(stats, len(labels))[1].double()
        for it in items:
            n, doc = len(it["ids"]), it["doc"]["uid"]
            gold = decode([labels[y] for y in it["labels"][1:n]], offset=1)
            for kind in kinds:
                passes = []
                total, weight, draws = 0, 0, random.Random(f"{doc}|{view}")
                for k in range(1, max(MEAN_SIZES) + 1):
                    name = view if k == 1 or kind == "drop" else f"{view}_cut" if kind == "sure" else f"{view}_{kind}"
                    if k > 1 and kind in RULES:
                        edges = boxes_for(it, view)
                        edges = [False] + [edges[a] != edges[b] for a, b in zip(first, first[1:])]
                        it["doc"]["flip"], name = RULES[kind]((total / weight).numpy(), edges, draws, k), f"{view}_flip"
                    batch = to_device(collate([it], [name], pad_id, draws), device)
                    model.train(kind == "drop" and k > 1)
                    with autocast(device):
                        logits = view_logits(model, batch)
                    first, same = words_of(it, batch["bbox"][0, 0].tolist())
                    p = logits[0, 0].float().softmax(-1)[first].double().cpu()
                    w = p.max(1, keepdim=True).values ** 4 if kind == "sure" else 1.0
                    total, weight = total + w * p, weight + w
                    if kind == "cut":  # the best pass of the page, picked with the gold labels: a ceiling, not a method
                        y = best_path((p + 1e-9).log(), same, table)
                        found = decode([labels[c] for c in to_tokens(y, first, n)[1:]], offset=1)
                        passes.append(doc_counts(found, gold, it["multi"], it["seg"]))
                    if k in MEAN_SIZES:
                        y = best_path((total / weight + 1e-9).log(), same, table)
                        found = decode([labels[c] for c in to_tokens(y, first, n)[1:]], offset=1)
                        out.setdefault(f"{view}:{kind}{'x' if kind[-1].isdigit() else ''}{k}@chain", []).append(doc_counts(found, gold, it["multi"], it["seg"]))
                if passes:
                    out.setdefault(f"{view}:best{len(passes)}@chain", []).append(max(passes, key=lambda c: scores([c])["f1"]))
    model.eval()
    return out


@torch.no_grad()
def evaluate_links(model, head, compat, items, labels, pad_id, device, betas=(0.0, 0.5, 1.0, 2.0), spans=None):
    """Retype the tagger's spans on the segment view. beta 0 uses each span on its own.

    "segment|gold" and "segment|goldlink" use gold links (beta 1), with and without knowing
    which spans have no parent. They are upper bounds, not results.
    """
    model.eval(), head.eval()
    types = [x[2:] for x in labels[1::2]]
    out = {f"segment|{b:g}": [] for b in betas} | {"segment|gold": [], "segment|goldlink": []}
    right = [0, 0, 0, 0]
    for it in items:
        batch = to_device(collate([it], ["segment"], pad_id), device)
        with autocast(device):
            logits, states = view_logits(model, batch, states=True)
        n = len(it["ids"])
        found = sorted(decode([labels[y] for y in logits[0, 0].argmax(-1)[1:n].tolist()], offset=1), key=lambda e: e[1])
        gold = decode([labels[y] for y in it["labels"][1:n]], offset=1)
        pos = [(a, b) for _, a, b in found]
        if pos:
            kind, parent = head(states[0, 0].float(), batch["bbox"][0, 0], pos)
            unary = 0.5 * (bio_evidence(logits[0, 0], pos, len(types)) + kind.float().log_softmax(1))
            right = [x + y for x, y in zip(right, link_accuracy(parent, pos, it["links"], len(types)))]
        for name in out:
            new, b = set(), name.split("|")[1]
            if pos:
                known = gold_parent_logits(parent, pos, it["links"], len(types), b == "gold") if b.startswith("gold") else parent
                pick = mean_field(unary, known, compat, 1.0 if b.startswith("gold") else float(b)).argmax(1).tolist()
                new = {(types[t], x, y) for t, (x, y) in zip(pick, pos) if t < len(types)}
            out[name].append(doc_counts(new, gold, it["multi"], it["seg"]))
            if spans is not None:
                spans.setdefault(name, []).append(sorted(new))
    print("link accuracy: with a parent %d/%d, without %d/%d" % tuple(right), flush=True)
    return out


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = label_list(a.data)
    tok = AutoTokenizer.from_pretrained(a.model, add_prefix_space=True)
    # The document tokenizer wants boxes; its plain-text base class does not.
    if "LayoutLMv3" in type(tok).__name__:
        from transformers import RobertaTokenizerFast
        tok = RobertaTokenizerFast.from_pretrained(a.model, add_prefix_space=True)

    train, test = load_docs(a.data, "train"), load_docs(a.data, "val")
    if a.holdout:
        train, test = holdout_split(train, a.holdout)
    if a.fold is not None:
        train, test = fold_split(train, a.fold)
    if a.limit:
        train, test = train[:a.limit], test[:a.limit]
    rest_pages = []
    if a.label_frac < 1:  # the same pages for every seed and model
        train, rest_pages = label_split(train, a.label_frac, a.fold or 0)
        print(f"{len(train)} labelled pages, {len(rest_pages)} without labels", flush=True)
    if "channel" in a.train_views:
        channel = Channel([(word_view(d), d["ocr_boxes"][a.channel_from]) for d in train])
        for d in train:
            d["channel"] = channel
    prep = lambda docs: [dict(encode(d, tok, labels, a.max_len), image=load_image(a.data, d)) for d in docs]
    train, test = prep(train), prep(test)

    model = build_model(a.model, labels, a.max_len, a.learn_boxes).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)
    head = None
    if a.link:
        if a.train_views != ["segment"]:
            raise SystemExit("--link is only implemented for --train_views segment")
        compat = compatibility([t["links"] for t in train], len(labels) // 2 + 1).to(device)
        head = LinkHead(model.config.hidden_size, len(labels) // 2 + 1).to(device)
        opt.add_param_group({"params": list(head.parameters()), "weight_decay": 0.01, "lr": 10 * a.lr})
    average = copy.deepcopy(model).eval().requires_grad_(False) if a.ema else None
    pool, semi, donors = [], None, []
    if a.semi:
        pool = prep(rest_pages if a.semi != "labelled" else [it["doc"] for it in train])
        if a.swap or a.semi == "labelled":
            donors = [gold_page(a.data, it["doc"], labels) for it in train]
        if a.semi == "labelled":
            pool = [dict(it, page=d, allowed=word_sets_to_tokens(d.allowed.tolist(), it["word_of"])) for it, d in zip(pool, donors)]
        elif a.semi == "pseudo":  # the gold labels of these pages are dropped here
            sets = np.load(a.pseudo.format(fold=a.fold))
            pool = [dict(it, allowed=word_sets_to_tokens(sets[it["doc"]["uid"]].tolist(), it["word_of"])) for it in pool
                    if it["doc"]["uid"] in sets]
            if a.soft:
                for it in pool:
                    it["soft"] = soft_tokens(torch.from_numpy(sets[it["doc"]["uid"] + "|q"]).float(), it["word_of"])
            if a.swap:
                judge = np.load(a.swap_judge.format(fold=a.fold)) if a.swap_judge else sets
                for it in pool:
                    uid = it["doc"]["uid"]
                    it["page"] = Page(a.data, it["doc"], sets[uid], sets[uid + "|y"], labels, judge[uid])
                gone = [k for it in pool for k in it["page"].doubt]
                print(f"bands with doubt {100 * np.mean(np.array(gone) > 0):.0f}%, more than half {100 * np.mean(np.array(gone) > 0.5):.0f}%, of {len(gone)}", flush=True)
                if a.swap_into == "labelled":
                    gold = donors
                    donors = [it["page"] for it in pool]
                    pool = [dict(it, page=d, allowed=word_sets_to_tokens(d.allowed.tolist(), it["word_of"])) for it, d in zip(prep([it["doc"] for it in train]), gold)]
        else:
            semi = SelfTraining(a.semi, len(labels), model.config.hidden_size).to(device)
            if a.semi in MEMORY:
                opt.add_param_group({"params": list(semi.parameters()), "weight_decay": 0.01})
        for it in pool:
            it["labels"] = None
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * a.steps), a.steps)

    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype(device) == torch.float16)

    rng, queue, start = random.Random(a.seed), [], time.time()
    pool_queue, extra, kept, semi_views = [], 0.0, 0.0, a.semi_views.split(",")

    def unlabelled_loss():
        nonlocal pool_queue
        if len(pool_queue) < a.batch:
            pool_queue += rng.sample(range(len(pool)), len(pool))
        while len(pool_queue) < a.batch:
            pool_queue += rng.sample(range(len(pool)), len(pool))
        items = [dict(pool[pool_queue.pop(0)]) for _ in range(a.batch)]
        if a.swap:
            items = [rng.random() < a.swap_prob and swapped_item(it["page"], donors, a.swap, a.swap_by, rng, tok, labels, a.max_len, image_tensor)
                     or it for it in items]
        for it in items:
            it["labels"] = [-100] * len(it["ids"])
        weak = to_device(collate(items, semi_views[:1], tok.pad_token_id, rng), device)
        masked = [dict(it, ids=mask_words(it["ids"], it["word_of"], tok.mask_token_id, rng)) for it in items]
        strong = to_device(collate(masked, semi_views[1:], tok.pad_token_id, rng), device)
        valid = strong["attention_mask"].bool()
        valid[:, 0] = False
        with autocast(device):
            out, states = view_logits(model, strong, states=True)
        if a.semi in ("pseudo", "labelled"):
            n = valid.shape[1]
            if a.soft:
                q = torch.stack([F.pad(it["soft"], (0, 0, 0, n - len(it["soft"]))) for it in items]).to(device)
                return soft_loss(out[0], q, valid), 1.0
            full = [True] * len(labels)
            allowed = torch.tensor([it["allowed"] + [full] * (n - len(it["allowed"])) for it in items], device=device)
            return allowed_loss(out[0], allowed, valid), (~allowed.all(-1) & valid).sum().item() / valid.sum().item()
        with torch.no_grad(), autocast(device):
            before, before_states = view_logits(average or model, weak, states=True)
        return semi(before[0], out[0], valid, before_states[0], states[0])
    model.train()
    for step in range(1, a.steps + 1):
        for _ in range(a.accum):
            if len(queue) < a.batch:
                order = list(range(len(train)))
                rng.shuffle(order)
                queue += order
            items = [train[queue.pop(0)] for _ in range(a.batch)]
            views = [[rng.choice(a.train_views)] for _ in items] if a.sample_one else a.train_views
            batch = to_device(collate(items, views, tok.pad_token_id, rng), device)
            with autocast(device):
                logits, states = view_logits(model, batch, states=True) if head or a.semi in MEMORY else (view_logits(model, batch), None)
            loss, ce, js = consensus_loss(logits, batch["labels"], a.lam)
            if head:
                loss = loss + a.link * sum(link_loss(*head(states[0, i].float(), batch["bbox"][0, i], it["links"]["spans"]), it["links"])
                                           for i, it in enumerate(items)) / len(items)
            if a.semi in MEMORY:
                semi.remember(logits[0].detach(), states[0].detach(), batch["labels"])
            if pool and step > a.start_u:
                extra, kept = unlabelled_loss()
                loss = loss + a.lam_u * extra
            scaler.scale(loss / a.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
        if average:
            with torch.no_grad():
                d = min(a.ema, step / (step + 10))  # follow closely at the start
                torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - d)
        if step % 50 == 0 or step == 1 or step == a.steps:
            print(f"step {step} ce {ce:.4f} js {js:.4f} {f"unlabelled {extra:.4f} kept {kept:.2f} " if pool else ""}{time.time() - start:.0f}s", flush=True)

    if average:
        model = average
    train_seconds = round(time.time() - start)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.type == "cuda" else None
    spans = {} if a.save_spans else None
    probs = {} if a.save_probs and a.paths else None
    counts = evaluate(model, test, labels, tok.pad_token_id, device, a.eval.split(","), a.noise_draws, spans,
                      train if a.paths else None, probs)
    if a.mean_eval:
        counts.update(evaluate_mean(model, test, labels, tok.pad_token_id, device, train, a.mean_eval.split(","), a.mean_kinds.split(",")))
    if head:
        counts.update(evaluate_links(model, head, compat, test, labels, tok.pad_token_id, device, spans=spans))
    result = {"args": vars(a), "train_seconds": train_seconds, "peak_gpu_gb": peak, "uids": [t["doc"]["uid"] for t in test],
              "scores": {k: scores(c) for k, c in counts.items()}, "counts": counts}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result))
    if spans is not None:
        pages = [{"uid": t["doc"]["uid"], "gold": sorted(decode([labels[y] for y in t["labels"][1:]], offset=1)),
                  "multi": sorted(t["multi"]), "seg": t["seg"]} for t in test]
        (out / "spans.json").write_text(json.dumps({"pages": pages, "pred": spans}))
    if probs is not None:
        np.savez_compressed(out / "probs.npz", labels=np.array(labels), **probs)
        if rest_pages and a.unlabelled_eval:  # gold labels are used only to measure
            probs = {}
            found = evaluate(model, prep(rest_pages), labels, tok.pad_token_id, device, a.unlabelled_eval.split(","), a.noise_draws,
                             None, train, probs)
            np.savez_compressed(out / "unlabelled.npz", labels=np.array(labels), **probs)
            for k, c in found.items():
                print(f"unlabelled {k:20s} F1 {scores(c)['f1']:.2f}")
    if a.save_model:
        model.save_pretrained(out / "model")
    for k, s in result["scores"].items():
        print(f"{k:20s} F1 {s['f1']:.2f}  cross-segment recall {s['cross_segment_recall']:.2f}")
    return result


if __name__ == "__main__":
    main()
