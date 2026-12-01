"""Audit entry point: recompute Tables 3-11 of the paper (and the rows of this study in Table 12) from the released
predictions and compare them with the printed values.

    python audit/run_audit.py --data /path/to/kaggle_dataset [--overlay DIR] [--published audit/published_values.csv]
                              [--kp20k-train-ori kp20k_train_ori_v2.json] [--out audit_out] [--tol 0.005]
                              [--stats-small-sets]

--data      the Kaggle dataset folder (inputs_test/, predictions/, human_eval/, retrieval/).
--overlay   optional folder with the same layout (predictions/<cond>/seed<N>/<set>_hypotheses.txt) whose files
            replace those of --data (e.g. the v1.1 DWT-BART predictions of the small test sets).
--published values printed in the paper (table,row,column,value). published_values.csv = revised paper (release v1.1,
            Kaggle version 2); published_values_v1.0.csv = the values before the shared-neighbour fix of the small
            test sets (use it with the v1.0 / Kaggle version 1 predictions).
--kp20k-train-ori  the preprocessed KP20k training file (rebuilt by data_prep/t5v2_build_conditions.py); only needed
            for the coverage column of Table 10, which is skipped without it.

What it does:
 1. scores every prediction file with evaluation/evaluate.py through the per-document replica in
    evaluation/paired_bootstrap.py (present/absent decided on the ORIGINAL title+abstract, <peos> removed as in
    evaluation/evaluate_nopeos.py), macro P/R at 5 and M, F1 = F1(mean P, mean R);
 2. builds Tables 3-11 and the BART / DWT-BART rows of Table 12 (Table 7: paired bootstrap, 10,000 resamples, numpy
    default_rng(12345), multinomial resample counts in chunks of 250, percentile CI, shifted-null two-sided p,
    pooled over the three seeds; Table 11: mean of the per-article differences, 10,000 article resamples with
    default_rng(0), Wilcoxon signed-rank test over articles, Krippendorff's alpha (ordinal) between the two
    evaluators of each form);
 3. compares every number with --published and prints each difference larger than --tol (all numbers in a cell are
    compared: mean and sd, difference and CI bounds; '<0.001' must match '<0.001');
 4. writes the neighbour ids per condition and the near-duplicate exclusions (KP20k from retrieval/*.npy, small test
    sets from audit/data/), the dataset pins and Krapivin ids check, and the run configuration per machine.
 5. with --stats-small-sets: writes the stats files of the four small test sets (Inspec, Krapivin-400/397, NUS,
    SemEval-2010; all 8 conditions) in the format of the Kaggle folder stats/retr9_stats/, computed with
    evaluation/paired_bootstrap.py from the prediction files used for the tables (Kaggle version 2:
    stats/retr9_stats_v2/).
Outputs in --out: computed_values.csv, comparison.csv, neighbours_*.csv.gz, exclusions_test.csv.gz, AUDIT_REPORT.md
(and retr9_stats_small_sets/ with --stats-small-sets).
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "evaluation"))
import evaluate_nopeos as NP  # noqa: E402
import paired_bootstrap as PB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--overlay", default="")
ap.add_argument("--published", default=os.path.join(HERE, "published_values.csv"))
ap.add_argument("--kp20k-train-ori", default="")
ap.add_argument("--out", default="audit_out")
ap.add_argument("--tol", type=float, default=0.005)
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--stats-small-sets", action="store_true",
                help="also write stats/retr9_stats-format files for the four small test sets (all 8 conditions) to <out>/retr9_stats_small_sets/")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)

SEEDS = [1234, 42, 2024]
SETS = ["kp20k", "inspec", "krapivin400", "krapivin397", "nus", "semeval"]
NAME = {"kp20k": "KP20k", "inspec": "Inspec", "krapivin400": "Krapivin-400", "krapivin397": "Krapivin-397", "nus": "NUS",
        "semeval": "SemEval-2010"}
MAIN = {"BART": "ori", "Topic label": "topic", "Shuffled topic": "shuffled", "DWT-BART (keyphrases only)": "st5", "DWT-BART": "st5t"}
UM = "−"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pred_path(cond, seed, ds):
    rel = os.path.join("predictions", cond, f"seed{seed}", f"{ds}_hypotheses.txt")
    if a.overlay and os.path.exists(os.path.join(a.overlay, rel)):
        return os.path.join(a.overlay, rel)
    return os.path.join(a.data, rel)


# ------------------------------------------------------------------ scoring
E = PB.load_evaluate(os.path.join(REPO, "evaluation", "evaluate.py"))
SCORER = PB.DocScorer(E, ["5", "M"])
PREP, SC, USED = {}, {}, {}


def prepared(ds):
    if ds not in PREP:
        src, refs = PB.read_references(os.path.join(a.data, "inputs_test", "ori", f"{ds}_test_ori_v2.json"), keep_peos=False)
        PREP[ds] = SCORER.prepare_sources(src, refs)
    return PREP[ds]


def scores(cond, seed, ds):
    key = (cond, seed, ds)
    if key not in SC:
        p = pred_path(cond, seed, ds)
        USED[key] = p
        cp = os.path.join(a.out, "cache", f"{cond}_{seed}_{ds}_{md5(p)[:16]}.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            SC[key] = {tuple(k.split("|")): z[k] for k in z.files}
        else:
            hyps = PB.read_hypotheses(p, keep_peos=False)
            assert len(hyps) == len(prepared(ds)), (p, len(hyps))
            out, _ = SCORER.score(prepared(ds), hyps)
            SC[key] = {(t, str(k), m): v for (t, k, m), v in out.items()}
            np.savez_compressed(cp, **{"|".join(k): v for k, v in SC[key].items()})
    return SC[key]


def corpus(sc, tag, k, m):
    p, r = sc[(tag, k, "P")].mean(), sc[(tag, k, "R")].mean()
    return float({"P": p, "R": r, "F1": PB.f1(p, r)}[m])


def ms(cond, ds, tag, k, m="F1", seeds=SEEDS):
    v = [100 * corpus(scores(cond, s, ds), tag, k, m) for s in seeds]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def boot_pooled(ds, pairs, n_boot):
    """pairs: list of (condA, condB, tag, k). Same resample counts for every pair (fresh default_rng(12345) per test
    set, as paired_bootstrap.py). Returns {pair: (diff, lo, hi, p)} in points."""
    n = len(prepared(ds))
    rng = np.random.default_rng(12345)
    pvec = np.full(n, 1.0 / n)
    vec = {}
    for (ca, cb, t, k) in pairs:
        for c in (ca, cb):
            for s in SEEDS:
                sc = scores(c, s, ds)
                vec[(c, s, t, k)] = (sc[(t, k, "P")].astype(np.float64), sc[(t, k, "R")].astype(np.float64))
    d = {pr: [] for pr in pairs}
    for b0 in range(0, n_boot, 250):
        W = rng.multinomial(n, pvec, size=min(250, n_boot - b0)).astype(np.float64)
        for (ca, cb, t, k) in pairs:
            st = []
            for c in (ca, cb):
                st.append(np.mean([PB.f1(W @ vec[(c, s, t, k)][0] / n, W @ vec[(c, s, t, k)][1] / n) for s in SEEDS], axis=0))
            d[(ca, cb, t, k)].append(st[0] - st[1])
    out = {}
    for pr in pairs:
        ca, cb, t, k = pr
        obs = np.mean([corpus(scores(ca, s, ds), t, k, "F1") for s in SEEDS]) - np.mean([corpus(scores(cb, s, ds), t, k, "F1") for s in SEEDS])
        dd = np.concatenate(d[pr])
        lo, hi = np.percentile(dd, [2.5, 97.5])
        p = (1 + np.sum(np.abs(dd - obs) >= abs(obs) - 1e-12)) / (len(dd) + 1)
        out[pr] = (100 * obs, 100 * lo, 100 * hi, p)
    return out


# ------------------------------------------------------------------ formatting
f2 = lambda x: f"{x:.2f}"
pm = lambda m, s: f"{m:.2f} ± {s:.2f}"
sgn = lambda x: f"{x:+.2f}".replace("-", UM)
ci = lambda d, lo, hi: f"{sgn(d)} [{sgn(lo)}, {sgn(hi)}]"
pval = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
COMP = []


def put(t, row, col, val):
    COMP.append(dict(table=f"Table {t}", row=row, column=col, value=val))


# ------------------------------------------------------------------ Tables 3, 4, 8 / 6 / 9
for t, tag in [(3, "absent"), (4, "present"), (8, "all")]:
    for ds in SETS:
        for k in ["5", "M"]:
            for col, c in MAIN.items():
                put(t, f"{NAME[ds]} / F1@{k}", col, pm(*ms(c, ds, tag, k)))
for ds in SETS:
    for tag in ["present", "absent"]:
        for m in ["P", "R"]:
            for col, c in MAIN.items():
                put(6, f"{NAME[ds]} / {tag.capitalize()} / {m}@M", col, f2(ms(c, ds, tag, "M", m)[0]))
T9 = {"BART": "ori", "Topic label (text)": "topic", "Shuffled (text)": "shuffled", "Topic emb.": "topic_emb", "Shuffled emb.": "shuffled_emb"}
for ds in SETS:
    for tag in ["absent", "present"]:
        for col, c in T9.items():
            put(9, f"{NAME[ds]} / {tag.capitalize()}", col, f2(ms(c, ds, tag, "M", seeds=[1234])[0]))
T12 = {"KP20k": "kp20k", "Inspec": "inspec", "Krapivin": "krapivin400", "NUS": "nus", "SemEval-2010": "semeval"}
for tag in ["present", "absent"]:
    for k in ["5", "M"]:
        for model, c in [("BART", "ori"), ("DWT-BART", "st5t")]:
            for col, ds in T12.items():
                put(12, f"{tag.capitalize()} keyphrases, F1@{k} / {model}", col, f2(ms(c, ds, tag, k)[0]))
print("Tables 3, 4, 6, 8, 9, 12 computed", flush=True)

# ------------------------------------------------------------------ Table 7
for ds in SETS:
    pairs = [("st5t", b, t, "M") for b in ["ori", "topic", "st5"] for t in ["absent", "present"]]
    res = boot_pooled(ds, pairs, a.n_boot)
    for b, col in [("ori", "DWT-BART − BART"), ("topic", "DWT-BART − topic label"), ("st5", "DWT-BART − keyphrases only")]:
        for t in ["absent", "present"]:
            d, lo, hi, p = res[("st5t", b, t, "M")]
            put(7, f"{NAME[ds]} / {t.capitalize()}", col, ci(d, lo, hi))
            put(7, f"{NAME[ds]} / {t.capitalize()}", f"p ({col})", pval(p))
    print(f"Table 7 {ds} done", flush=True)

# ------------------------------------------------------------------ Table 5
ALT5, NOREF = {}, {}
for ds in SETS:
    rows = [json.loads(l) for l in open(os.path.join(a.data, "inputs_test", "ori", f"{ds}_test_ori_v2.json"), encoding="utf-8") if l.strip()]
    stem = lambda ph: " ".join(E.stem_word_list(ph.strip().split(" ")))
    tok, pk, ak = [], [], []
    for r in rows:
        parts = [x.strip() for x in r["tgt"].split(";")]
        i = parts.index("<peos>") if "<peos>" in parts else len(parts)
        pk.append(len({stem(x) for x in parts[:i] if x}))
        ak.append(len({stem(x) for x in parts[i + 1:] if x}))
        tok.append(len(r["src"].split()))
    put(5, NAME[ds], "Docs.", f"{len(rows):,}")
    put(5, NAME[ds], "Avg. tokens", f"{np.mean(tok):.1f}")
    put(5, NAME[ds], "PK per doc.", f"{np.mean(pk):.2f}")
    put(5, NAME[ds], "AK per doc.", f"{np.mean(ak):.2f}")
    put(5, NAME[ds], "AK share (%)", f"{100 * sum(ak) / (sum(ak) + sum(pk)):.1f}")
    # the same counts as evaluate.py parses the targets: a document without any keyphrase gets one empty "absent"
    # target there; used only to explain a difference with the printed value
    sp = np.array([len(tr["present"]) for _, tr in prepared(ds)])
    sa = np.array([len(tr["absent"]) for _, tr in prepared(ds)])
    ALT5[(NAME[ds], "PK per doc.")] = f"{sp.mean():.2f}"
    ALT5[(NAME[ds], "AK per doc.")] = f"{sa.mean():.2f}"
    ALT5[(NAME[ds], "AK share (%)")] = f"{100 * sa.sum() / (sa.sum() + sp.sum()):.1f}"
    NOREF[NAME[ds]] = sum(1 for r in rows if not [x for x in r["tgt"].split(";") if x.strip() and x.strip() != "<peos>"])

# ------------------------------------------------------------------ Table 10
T10 = [("BART (no added text)", "ori", None), ("Random documents, keyphrases only", "r5", "random"),
       ("Same topic, keyphrases only (DWT-BART without titles)", "st5", "same_topic"), ("Unrestricted, keyphrases only", "g5", "global"),
       ("Same topic, titles + keyphrases (DWT-BART)", "st5t", "same_topic"), ("Unrestricted, titles + keyphrases", "g5t", "global")]
cov = {}
if a.kp20k_train_ori:
    train_kps = []
    for l in open(a.kp20k_train_ori, encoding="utf-8-sig"):
        if l.strip():
            parts = [x.strip() for x in json.loads(l)["tgt"].split(";")]
            train_kps.append([x for x in parts if x and x != "<peos>"])
    test = [json.loads(l) for l in open(os.path.join(a.data, "inputs_test", "ori", "kp20k_test_ori_v2.json"), encoding="utf-8") if l.strip()]
    stem = lambda ph: " ".join(E.stem_word_list(ph.strip().split(" ")))
    gold = []
    for r in test:
        parts = [x.strip() for x in r["tgt"].split(";")]
        i = parts.index("<peos>") if "<peos>" in parts else len(parts)
        gold.append({stem(x) for x in parts[i + 1:] if x})
    for mode in ["random", "same_topic", "global"]:
        nbr = np.load(os.path.join(a.data, "retrieval", f"nbr_test_{mode}.npy"))[:, :5]
        rec = [len(g & {stem(k) for j in row if j >= 0 for k in train_kps[j]}) / len(g) for g, row in zip(gold, nbr) if g]
        cov[mode] = 100 * float(np.mean(rec))
for row, c, mode in T10:
    for col, tag in [("Absent F1@M", "absent"), ("Present F1@M", "present"), ("All F1@M", "all")]:
        put(10, row, col, pm(*ms(c, "kp20k", tag, "M")))
    put(10, row, "Coverage (%)", "–" if mode is None else (f"{cov[mode]:.2f}" if mode == "random" else f"{cov[mode]:.1f}") if mode in cov else "not computed (needs --kp20k-train-ori)")

# ------------------------------------------------------------------ Table 11
from scipy import stats  # noqa: E402
he = list(csv.DictReader(open(os.path.join(a.data, "human_eval", "human_evaluation_ratings_anonymised.csv"), encoding="utf-8-sig")))
ASP = [("Faithfulness", "Faithfulness"), ("Duplication*", "Duplication"), ("Semantic similarity*", "Semantic similarity"), ("Usefulness", "Usefulness")]


def kalpha_ordinal(units, values=(1, 2, 3, 4, 5)):
    idx = {v: i for i, v in enumerate(values)}
    o = np.zeros((len(values), len(values)))
    for u in units:
        if len(u) < 2:
            continue
        for i in range(len(u)):
            for j in range(len(u)):
                if i != j:
                    o[idx[u[i]], idx[u[j]]] += 1 / (len(u) - 1)
    nc = o.sum(1)
    n = nc.sum()
    D = np.zeros_like(o)
    for c in range(len(values)):
        for k in range(len(values)):
            if c != k:
                lo, hi = min(c, k), max(c, k)
                D[c, k] = (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
    return 1 - (o * D).sum() / ((np.outer(nc, nc) * D).sum() / (n - 1))


def wil(v):
    v = np.asarray(v, dtype=float)
    return float(stats.wilcoxon(v).pvalue) if np.any(v != 0) else 1.0


for lab, asp in ASP:
    x = [r for r in he if r["aspect"] == asp]
    by = defaultdict(dict)
    for r in x:
        by[(int(r["form"]), int(r["article"]), r["dataset"], r["evaluator"])][r["model"]] = int(r["score"])
    art = defaultdict(list)
    for (fm, ar, dsn, ev), v in by.items():
        art[(fm, ar, dsn)].append(v["DWT-BART"] - v["BART"])
    keys = sorted(art)
    diffs = np.array([np.mean(art[k_]) for k_ in keys])
    rng = np.random.default_rng(0)
    bs = [rng.choice(diffs, len(diffs)).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    kp = np.array([k_[2] == "kp20k" for k_ in keys])
    units = defaultdict(list)
    for r in x:
        units[(r["form"], r["article"], r["model"])].append(int(r["score"]))
    put(11, lab, "BART", f2(np.mean([int(r["score"]) for r in x if r["model"] == "BART"])))
    put(11, lab, "DWT-BART", f2(np.mean([int(r["score"]) for r in x if r["model"] == "DWT-BART"])))
    put(11, lab, "Difference [95% CI]", ci(diffs.mean(), lo, hi))
    put(11, lab, "p", f"{wil(diffs):.2f}")
    put(11, lab, "KP20k diff. (p)", f"{sgn(diffs[kp].mean())} ({wil(diffs[kp]):.2f})")
    put(11, lab, "Other diff. (p)", f"{sgn(diffs[~kp].mean())} ({wil(diffs[~kp]):.2f})")
    put(11, lab, "α", f2(kalpha_ordinal(list(units.values()))).replace("-", UM))
print("Tables 5, 10, 11 computed", flush=True)

with open(os.path.join(a.out, "computed_values.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["table", "row", "column", "value"])
    w.writeheader()
    w.writerows(COMP)

# ------------------------------------------------------------------ comparison
NUM = re.compile(r"[+\-]?\d[\d,]*\.?\d*")


def nums(s):
    s = s.replace(UM, "-")
    return [float(x.replace(",", "")) for x in NUM.findall(s)]


pub = list(csv.DictReader(open(a.published, encoding="utf-8")))
comp = {(r["table"], r["row"], r["column"]): r["value"] for r in COMP}
cmp_rows, n_diff = [], 0
for r in pub:
    key = (r["table"], r["row"], r["column"])
    c = comp.get(key)
    if c is None:
        status, dmax = "not computed", ""
    elif "not computed" in c:
        status, dmax = "skipped", ""
    elif ("<0.001" in r["value"]) or ("<0.001" in c) or not nums(r["value"]):
        status, dmax = ("ok" if r["value"].strip() == c.strip() else "DIFF"), ""
    else:
        a_, b_ = nums(r["value"]), nums(c)
        if len(a_) != len(b_):
            status, dmax = "DIFF", ""
        else:
            dm = max(abs(x - y) for x, y in zip(a_, b_))
            status, dmax = ("DIFF" if dm > a.tol + 1e-9 else "ok"), f"{dm:.4f}"
    note = ""
    if status == "DIFF" and r["table"] == "Table 5" and ALT5.get((r["row"], r["column"])) == r["value"]:
        note = (f"explained: the printed value counts targets as evaluate.py parses them, where each document without any "
                f"keyphrase ({NOREF[r['row']]} in {r['row']}) gets one empty absent target; the audit counts real keyphrases")
    n_diff += status == "DIFF"
    cmp_rows.append(dict(table=r["table"], row=r["row"], column=r["column"], published=r["value"], computed=c or "", max_abs_diff=dmax, status=status, note=note))
with open(os.path.join(a.out, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(cmp_rows[0]))
    w.writeheader()
    w.writerows(cmp_rows)

# ------------------------------------------------------------------ stats files of the small test sets (optional)
STATS_SETS = ["inspec", "krapivin397", "krapivin400", "nus", "semeval"]
STATS_CONDS = ["ori", "topic", "shuffled", "r5", "st5", "st5t", "g5", "g5t"]
STATS_PAIRS = ["st5t:st5", "st5t:ori", "st5t:topic", "st5t:g5", "st5t:g5t", "st5:topic"]
STATS_FILES = ["retr9_mean_std.csv", "retr9_mean_std.md", "retr9_per_seed_scores.csv", "retr9_results_summary.csv"]
if a.stats_small_sets:
    # same tool and settings as stats/retr9_stats/ (evaluation/paired_bootstrap.py, 10,000 resamples,
    # default_rng(12345) per test set, the same pairs), on the prediction files used above (overlay included)
    work = os.path.join(a.out, "cache", "retr9_small_sets")
    os.makedirs(work, exist_ok=True)
    spec = {"references": {ds: os.path.abspath(os.path.join(a.data, "inputs_test", "ori", f"{ds}_test_ori_v2.json")) for ds in STATS_SETS},
            "systems": [{"condition": c, "seed": sd, "dataset": ds, "hyp": os.path.abspath(pred_path(c, sd, ds))}
                        for c in STATS_CONDS for sd in SEEDS for ds in STATS_SETS]}
    json.dump(spec, open(os.path.join(work, "spec.json"), "w"), indent=1)
    with open(os.path.join(work, "paired_bootstrap.log"), "w") as lf:
        subprocess.run([sys.executable, "-B", os.path.join(REPO, "evaluation", "paired_bootstrap.py"), "--spec", os.path.join(work, "spec.json"),
                        "--pairs", *STATS_PAIRS, "--evaluate_py", os.path.join(REPO, "evaluation", "evaluate.py"),
                        "--n_boot", str(a.n_boot), "--out_dir", work, "--prefix", "retr9"], check=True, stdout=lf, stderr=subprocess.STDOUT)
    os.makedirs(os.path.join(a.out, "retr9_stats_small_sets"), exist_ok=True)
    for f in STATS_FILES:
        shutil.copyfile(os.path.join(work, f), os.path.join(a.out, "retr9_stats_small_sets", f))
    print("stats of the small test sets written", flush=True)

# ------------------------------------------------------------------ neighbours, exclusions, pins, run configuration
train_ids = [l.strip() for l in open(os.path.join(a.data, "inputs_test", "ids", "kp20k_train_ids.txt")) if l.strip()]
kp_ids = [l.strip() for l in open(os.path.join(a.data, "inputs_test", "ids", "kp20k_test_ids.txt")) if l.strip()]
with gzip.open(os.path.join(a.out, "neighbours_kp20k_test.csv.gz"), "wt", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["doc", "doc_id", "conditions", "rank", "train_row", "train_id"])
    for mode, conds in [("same_topic", "st5;st5t"), ("global", "g5;g5t"), ("random", "r5")]:
        nbr = np.load(os.path.join(a.data, "retrieval", f"nbr_test_{mode}.npy"))[:, :5]
        for i, row in enumerate(nbr):
            for rk, j in enumerate(row):
                if j >= 0:
                    w.writerow([i, kp_ids[i], conds, rk, int(j), train_ids[j]])
NB = json.load(open(os.path.join(HERE, "data", "neighbours_small_sets.json")))
with gzip.open(os.path.join(a.out, "neighbours_small_sets.csv.gz"), "wt", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "doc", "doc_id", "condition", "rank", "train_row", "train_id", "recovery_status"])
    for ds in ["inspec", "krapivin400", "nus", "semeval"]:
        for cond in ["r5", "st5", "st5t_v1.0", "st5t", "g5", "g5t"]:
            for i, (row, st) in enumerate(zip(NB[ds][cond]["neighbours"], NB[ds][cond]["status"])):
                for rk, j in enumerate(row):
                    w.writerow([ds, i, NB[ds]["doc_ids"][i], cond, rk, j, train_ids[j] if j >= 0 else "", st])
shutil.copyfile(os.path.join(HERE, "data", "exclusions_test.csv.gz"), os.path.join(a.out, "exclusions_test.csv.gz"))
pins = json.load(open(os.path.join(HERE, "datasets_pinned.json")))
k400 = [l.strip() for l in open(os.path.join(a.data, "inputs_test", "ids", "krapivin400_test_ids.txt")) if l.strip()]
k400_ok = k400 == [l.strip() for l in open(os.path.join(HERE, "krapivin400_ids.txt")) if l.strip()]
k397 = [l.strip() for l in open(os.path.join(HERE, "krapivin397_ids.txt")) if l.strip()]
src400 = [json.loads(l)["src"] for l in open(os.path.join(a.data, "inputs_test", "ori", "krapivin400_test_ori_v2.json"), encoding="utf-8") if l.strip()]
src397 = [json.loads(l)["src"] for l in open(os.path.join(a.data, "inputs_test", "ori", "krapivin397_test_ori_v2.json"), encoding="utf-8") if l.strip()]
pos = {s: k400[i] for i, s in enumerate(src400)}
k397_ok = [pos.get(s) for s in src397] == k397
runs = list(csv.DictReader(open(os.path.join(HERE, "run_configuration.csv"), encoding="utf-8")))

# ------------------------------------------------------------------ report
L = ["# Audit report", "", f"Data: {a.data}" + (f"; overlay: {a.overlay}" if a.overlay else ""), f"Published values: {a.published}",
     f"Tolerance: {a.tol}", "", "## Comparison with the printed values", ""]
by_t = defaultdict(lambda: defaultdict(int))
for r in cmp_rows:
    by_t[r["table"]][r["status"]] += 1
L += ["| table | cells | ok | different | skipped |", "|---|---|---|---|---|"]
for t in sorted(by_t, key=lambda s: int(s.split()[1])):
    v = by_t[t]
    L.append(f"| {t} | {sum(v.values())} | {v['ok']} | {v['DIFF']} | {v['skipped'] + v['not computed']} |")
L += ["", f"Differences larger than {a.tol}: {n_diff}"]
for r in cmp_rows:
    if r["status"] == "DIFF":
        L.append(f"- {r['table']} | {r['row']} | {r['column']}: printed {r['published']}, computed {r['computed']}" + (f" ({r['note']})" if r["note"] else ""))
L += ["", "## Prediction files used (overlay files marked)", ""]
n_ov = sum(1 for p in USED.values() if a.overlay and p.startswith(a.overlay))
L.append(f"{len(USED)} prediction files, {n_ov} from the overlay.")
L += ["", "## Dataset revisions", ""]
for rid, v in pins.items():
    if isinstance(v, dict) and "hf_commit" in v:
        L.append(f"- {rid}: commit {v['hf_commit']} (last modified {v['hf_last_modified']}); local files: " +
                 ", ".join(f"{x['file']} md5 {x['md5']} ({x['records']} records)" for x in v["local_files"]))
L += [f"- external baseline: {pins['external_baseline']}", "",
      f"Krapivin-400 ids equal audit/krapivin400_ids.txt: {k400_ok}; Krapivin-397 = Krapivin-400 without "
      f"{', '.join(open(os.path.join(HERE, 'krapivin397_removed_ids.txt')).read().split())}, order checked against the ori files: {k397_ok}", "",
      "## Neighbour ids and exclusions", "",
      "neighbours_kp20k_test.csv.gz (st5/st5t: same topic; g5/g5t: all training documents; r5: random), neighbours_small_sets.csv.gz "
      "(st5t_v1.0: lists behind the v1.0 inputs; st5t: v1.1, shared with st5; r5: regenerated random draws), exclusions_test.csv.gz (candidates removed by the "
      "cosine >= 0.95 or identical-title rule before the fifth kept neighbour).", "",
      "## Run configuration per machine", ""]
if a.stats_small_sets:
    L[-2:-2] = ["## Stats files of the small test sets", "",
                f"retr9_stats_small_sets/ ({', '.join(STATS_FILES)}): {', '.join(STATS_SETS)}; conditions {', '.join(STATS_CONDS)}; "
                f"pairs {', '.join(STATS_PAIRS)}; evaluation/paired_bootstrap.py, {a.n_boot} resamples.", ""]
for mach in sorted({r["machine"] for r in runs}):
    rr = [r for r in runs if r["machine"] == mach]
    gpus = sorted({r["gpu"] for r in rr if r["gpu"] != "not recorded"}) or ["not recorded"]
    L.append(f"- {mach} ({', '.join(gpus)}; transformers {', '.join(sorted({r['transformers'] for r in rr}))}): " +
             ", ".join(f"{r['condition']} s{r['seed']}" for r in rr))
L.append("")
L.append("All runs: " + ", ".join(sorted({f"lr {r['learning_rate']}, batch {r['per_device_train_batch_size']} x {r['gradient_accumulation_steps']}, "
                                         f"{r['num_train_epochs']} epochs, warmup {r['warmup_steps']}, {r['lr_scheduler_type']}, fp16 {r['fp16']}" for r in runs})))
open(os.path.join(a.out, "AUDIT_REPORT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
sys.exit(0)
