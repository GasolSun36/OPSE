"""N-gram contamination check: synthesized training questions vs. the evaluation benchmarks.

Checks whether the questions the synthesizer produced (the N=1,600 selected training pairs) overlap with the
evaluation sets (AIME24, AIME25, HMMT25, AMC23), and puts the numbers in context with public math datasets measured
the same way.

Benchmarks: the 173 questions of the four eval files under --data (default $DATA_DIR/verl, where
scripts/setup/download_eval_data.py writes them; DATA_DIR from the environment, e.g. after `source env.sh`, else
<repository>/data): AMC23 83 (AI-MO/aimo-validation-amc: AMC 12 problems from 2022 and 2023 with integer answers; its
2023 part is the 40-problem math-ai/amc23), AIME24 30, AIME25 30, HMMT25 30.

Inputs
  --synth NAME=PATH  one selected training set per model: a JSONL with the fields "problem" and "solution" (the hint),
                     or a stage-3 veRL parquet such as $DATA_DIR/verl/syn_hN/train.parquet (extra_info.problem /
                     extra_info.solution)
  reference corpora  read from the Hugging Face hub cache ($HF_HUB_CACHE, else $HF_HOME/hub, else
                     ~/.cache/huggingface/hub); fetch them once with
                       huggingface-cli download --repo-type dataset qwedsacf/competition_math
                       huggingface-cli download --repo-type dataset BytedTsinghua-SIA/DAPO-Math-17k
                       huggingface-cli download --repo-type dataset gneubig/aime-1983-2024
  Python             numpy, pandas, pyarrow, scikit-learn

Text normalisation (identical for every corpus): NFKC plus a map of Unicode math symbols to LaTeX (x, <=, pi, ...);
remove [asy]/tikz diagram code; unify \\dfrac/\\tfrac/\\cfrac -> \\frac, \\leq -> \\le, \\geq -> \\ge,
\\neq -> \\ne and \\frac13 -> \\frac{1}{3}; merge thousands separators (2,023 / 2{,}023 / 2,\\!023 -> 2023, but not
number lists such as (100,200)); drop \\begin{..}/\\end{..} (with an array/tabular column spec), LaTeX spacing,
sizing, dots, accent and font commands (\\left, \\overline, \\hat, \\ldots, \\mathrm, \\text, ...); lower-case;
tokenise into letter runs, digit runs and the operators + - * / = < > ^ ! |.  `$`, braces, backslashes and
punctuation are dropped.

Per benchmark question b and corpus C we compute
  * word n-gram hits (n = 8, 13): does b share any n-gram with any document of C (13-gram = the GPT-3 / PaLM
    contamination criterion; 8-gram is a more sensitive check);
  * max n-gram overlap ratio: max_d |G_n(b) & G_n(d)| / |G_n(b)| over documents d of C, and the number of benchmark
    questions whose max ratio reaches CONTAM_RATIO (one document covers at least half of the question's n-grams);
  * 50-character substring hit: b and some d share a substring of >= 50 characters of the normalised token string
    (GPT-4 style);
  * the n-gram hit counts after removing template n-grams. An n-gram of b is a template n-gram if it occurs in
    >= TEMPLATE_DF distinct problems of the public background corpora (MATH + DAPO + AIME 1983-2023), where
    near-duplicate background documents (sharing >= NEAR_DUP of the shorter one's 8-grams) count once and
    background copies of b itself (covering >= CONTAM_RATIO of b's 8-grams) are ignored. Typical template:
    "... can be written as m/n where m and n are relatively prime positive integers. Find m+n";
  * longest common substring (characters) with its closest documents, and TF-IDF (word 1-2 gram) nearest
    neighbours, which also catch reworded questions with little exact overlap.
A question with fewer than n tokens is matched on its whole token sequence (n_eff = len), so short questions are
still covered by the n = 13 metrics.

Corpora
  NAME/questions   per model NAME: the N=1,600 selected synthesized questions (the student's training questions)
  NAME/hints       the hints c paired with them (seen only by the teacher)
  math             MATH, all 12.5k problems (train + test; qwedsacf/competition_math)
  dapo             DAPO-Math-17k, deduplicated after removing its prompt template; rows with any CJK character dropped
  math_1600 / dapo_1600   random 1,600-question subsamples (5 seeds) of the two, to match the synthetic set's size
  aime_hist        AIME 1983-2023 (gneubig/aime-1983-2024, rows with Year < 2024)
  aime24_control   the AIME 2024 rows of the same dataset: an independent copy of part of AIME24 used as a
                   positive control -- the detector has to flag these

Outputs (in --out):
  summary.json                headline metrics per (corpus, benchmark)
  synth_novelty.json          reverse direction, per model: overlap of the synthetic questions with the public corpora
  template_ngrams.json        the benchmark n-grams classed as template phrases, per question
  NAME/per_question.json      per benchmark question: overlap scores and the closest synthetic questions
  NAME/shared_ngrams.json     every word 8-gram shared by a benchmark question and a synthetic question / hint
  NAME/synth_novelty.json     reverse direction with the per-question ratios
  NAME/judge_candidates.json  per benchmark question, the top synthetic candidates (TF-IDF, 8-gram and 50-char
                              matches) with full text, for the semantic (paraphrase) review

The outputs contain benchmark questions and answers (judge_candidates.json), so write them outside the repository
(e.g. under $OUT_DIR); the repository ships none of them.

Usage
  python scripts/contamination_check.py --out $OUT_DIR/contamination --synth syn_hN=$DATA_DIR/verl/syn_hN/train.parquet
  python scripts/contamination_check.py --out $OUT_DIR/contamination \
      --synth qwen3-4b=<selected set of Qwen3-4B, .parquet or .jsonl> olmo-3-7b=<...> ministral-3-8b=<...>
"""
import argparse
import difflib
import glob
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
BENCHMARKS = ["aime24", "aime25", "hmmt25", "amc23"]
NS = (8, 13)
CHAR_N = 50
TOP_TFIDF = 5          # TF-IDF neighbours kept per benchmark question
TOP_NGRAM = 3          # 8-gram neighbours kept per benchmark question
SUBSAMPLE = 1600
SEEDS = range(5)
TEMPLATE_DF = 5        # distinct background problems that make an n-gram a template phrase
NEAR_DUP = 0.5         # background documents sharing this share of 8-grams count as one problem
CONTAM_RATIO = 0.5     # one document covering this share of a question's n-grams = contaminated

_DIAGRAM = re.compile(r"\[asy\].*?\[/asy\]|\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", re.S)
_ENV = re.compile(r"\\begin\s*\{(?:array|tabular)\*?\}\s*\{[^}]*\}|\\(?:begin|end)\s*\{[^}]*\}")
_DROP = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|scriptstyle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|quad|qquad|"
    r"mathrm|mathbf|mathit|mathsf|mathcal|mathbb|operatorname|text|textbf|textit|textrm|emph|mbox|boxed|"
    r"overline|underline|overrightarrow|overleftrightarrow|widehat|hat|bar|vec|tilde|widetilde|"
    r"ldots|cdots|dots|dotsb|dotsc|vdots)(?![a-zA-Z])"
)
_ALIAS = [(re.compile(r"\\(?:dfrac|tfrac|cfrac)(?![a-zA-Z])"), r"\\frac"), (re.compile(r"\\leq(?![a-zA-Z])"), r"\\le"),
          (re.compile(r"\\geq(?![a-zA-Z])"), r"\\ge"), (re.compile(r"\\neq(?![a-zA-Z])"), r"\\ne")]
_UNICODE = {"×": r" \times ", "≤": r" \le ", "≥": r" \ge ", "≠": r" \ne ", "−": "-", "·": r" \cdot ", "π": r" \pi ",
            "θ": r" \theta ", "∞": r" \infty ", "°": r"^\circ ", "²": "^2", "³": "^3"}
_SPACE = re.compile(r"\\[,;:! ]")
_FRAC = re.compile(r"\\frac\s*(\d)\s*(\d)")
# thousands separators (2,023 / 2{,}023 / 2,\!023), but not number lists such as (100,200), {991,992,...} or 1,2,300
_SEP = r"(?:,\\!|\{,\}|\\,|,)"   # longest alternative first; also 1\,000
_THOUSANDS = re.compile(r"(?<![\d,(\[{])(?<!\\\{)\d{1,3}(?:" + _SEP + r"\d{3})+(?![\d])(?!\s*,\s*(?:\d|\\[lc]?dots))")
_TOK = re.compile(r"[a-z]+|\d+|[+\-*/=<>^!|]")
_CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def tokens(text):
    t = unicodedata.normalize("NFKC", "".join(_UNICODE.get(ch, ch) for ch in text))
    t = _DIAGRAM.sub(" ", t)
    for pat, rep in _ALIAS:
        t = pat.sub(rep, t)
    t = _FRAC.sub(r"\\frac{\1}{\2}", t)
    t = _THOUSANDS.sub(lambda m: re.sub(_SEP, "", m.group(0)), t)
    t = _ENV.sub(" ", t)
    t = _SPACE.sub(" ", _DROP.sub(" ", t))
    return _TOK.findall(t.lower())


def ngrams(toks, n):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def eff_ngrams(toks, n):
    """n-grams, or the whole sequence when it is shorter than n (empty only for empty text)."""
    return ngrams(toks, min(n, len(toks))) if toks else set()


def chargrams(s, n=CHAR_N):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def lcs(a, b):
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size, a[m.a:m.a + m.size]


# ---------------------------------------------------------------- data

def snap(repo):
    paths = glob.glob(os.path.join(HF, repo, "snapshots", "*"))
    if not paths:
        raise FileNotFoundError(f"{repo} not in the HF cache ({HF}); fetch it with "
                                f"huggingface-cli download --repo-type dataset {repo[10:].replace('--', '/', 1)}")
    return paths[0]


def load_benchmarks(data_dir):
    out = {}
    for b in BENCHMARKS:
        df = pd.read_parquet(os.path.join(data_dir, b, "val.parquet"))
        out[b] = [{"id": f"{b}-{int(r['extra_info']['index'])}", "text": r["extra_info"]["problem"],
                   "answer": str(r["reward_model"]["ground_truth"])} for _, r in df.iterrows()]
    return out


def default_data_dir():
    """$DATA_DIR/verl (a relative DATA_DIR is relative to the repository, as in env.sh), else <repository>/data/verl."""
    d = os.environ.get("DATA_DIR") or "data"
    return os.path.join(d if os.path.isabs(d) else os.path.join(REPO, d), "verl")


def load_synth(path):
    """(problems, hints) of a selected set: JSONL with problem / solution, or a veRL parquet (extra_info)."""
    if path.endswith(".parquet"):
        info = pd.read_parquet(path, columns=["extra_info"])["extra_info"]
        return [e["problem"] for e in info], [e["solution"] for e in info]
    rows = [json.loads(l) for l in open(path)]
    return [r["problem"] for r in rows], [r["solution"] for r in rows]


def load_refs():
    refs, info = {}, {}
    m = pd.read_parquet(glob.glob(os.path.join(snap("datasets--qwedsacf--competition_math"), "data", "*.parquet"))[0])
    refs["math"] = m["problem"].tolist()
    d = pd.read_parquet(os.path.join(snap("datasets--BytedTsinghua-SIA--DAPO-Math-17k"), "data",
                                     "dapo-math-17k.parquet"), columns=["prompt"])
    # strip the fixed instruction header (first paragraph) and footer (last paragraph), then deduplicate
    texts = list(dict.fromkeys(t.split("\n\n", 1)[1].rsplit("\n\n", 1)[0].strip()
                               for t in d["prompt"].map(lambda p: p[0]["content"])))
    refs["dapo"] = [t for t in texts if not _CJK.search(t)]
    info["dapo"] = {"unique_problems": len(texts), "dropped_non_english": len(texts) - len(refs["dapo"])}
    a = pd.read_csv(os.path.join(snap("datasets--gneubig--aime-1983-2024"), "AIME_Dataset_1983_2024.csv"))
    refs["aime_hist"] = a.loc[a.Year < 2024, "Question"].tolist()
    refs["aime24_control"] = a.loc[a.Year == 2024, "Question"].tolist()
    return refs, info


# ---------------------------------------------------------------- overlap engine

class Index:
    """Benchmark-side index: every benchmark word n-gram / char 50-gram -> benchmark question ids.
    Scanning a corpus then costs one set lookup per corpus n-gram."""

    def __init__(self, bench):
        self.items = [q for b in BENCHMARKS for q in bench[b]]
        self.toks = [tokens(q["text"]) for q in self.items]
        self.grams = {n: [eff_ngrams(t, n) for t in self.toks] for n in NS}
        self.glens = {n: sorted({min(n, len(t)) for t in self.toks if t}) for n in NS}
        self.cstr = [" ".join(t) for t in self.toks]
        self.cgrams = [chargrams(s) for s in self.cstr]
        self.post = {n: defaultdict(set) for n in NS}
        for n in NS:
            for i, g in enumerate(self.grams[n]):
                for x in g:
                    self.post[n][x].add(i)
        self.cpost = defaultdict(set)
        for i, g in enumerate(self.cgrams):
            for x in g:
                self.cpost[x].add(i)
        self.template = {n: [set() for _ in self.items] for n in NS}

    def doc_grams(self, t, n):
        """All n-grams of a document that could match a benchmark question under metric n."""
        out = set()
        for m in self.glens[n]:
            out |= ngrams(t, m)
        return out

    def set_templates(self, background):
        """Per question, mark the n-grams found in >= TEMPLATE_DF distinct background problems (near-duplicates
        merged, background copies of the question itself ignored)."""
        g8 = [eff_ngrams(t, 8) for t in background]
        def near_dup(a, b):
            return len(g8[a] & g8[b]) >= NEAR_DUP * max(min(len(g8[a]), len(g8[b])), 1)
        copy_cache = {}
        def is_copy(i, k):                      # background doc k covers >= CONTAM_RATIO of question i's 8-grams
            if (i, k) not in copy_cache:
                m = min(8, len(self.toks[i]))   # questions shorter than 8 tokens are one m-gram
                dk = g8[k] if m == 8 else ngrams(background[k], m)
                copy_cache[(i, k)] = len(self.grams[8][i] & dk) >= CONTAM_RATIO * max(len(self.grams[8][i]), 1)
            return copy_cache[(i, k)]
        for n in NS:
            bpost = defaultdict(list)
            for k, t in enumerate(background):
                for x in self.doc_grams(t, n):
                    if x in self.post[n]:
                        bpost[x].append(k)
            for x, docs in bpost.items():
                if len(docs) < TEMPLATE_DF:
                    continue
                for i in self.post[n][x]:
                    reps = []
                    for k in docs:
                        if is_copy(i, k) or any(near_dup(k, r) for r in reps):
                            continue
                        reps.append(k)
                        if len(reps) >= TEMPLATE_DF:
                            self.template[n][i].add(x)
                            break

    def scan(self, docs):
        """docs: list of token lists. Returns, per n, (bench_i, doc_j) -> #shared n-grams (all, and non-template
        only), and the set of (bench_i, doc_j) pairs sharing a >= 50-char substring."""
        shared = {n: Counter() for n in NS}
        shared_nt = {n: Counter() for n in NS}
        for j, t in enumerate(docs):
            for n in NS:
                for x in self.doc_grams(t, n):
                    for i in self.post[n].get(x, ()):
                        shared[n][(i, j)] += 1
                        if x not in self.template[n][i]:
                            shared_nt[n][(i, j)] += 1
        chit = set()
        for j, t in enumerate(docs):
            for x in chargrams(" ".join(t)):
                for i in self.cpost.get(x, ()):
                    chit.add((i, j))
        return shared, shared_nt, chit

    def per_question(self, shared, shared_nt, chit):
        """Per benchmark question: hit flags, max overlap ratio and best doc for each n, and 50-char hit flag."""
        res = []
        for _ in self.items:
            r = {"char50_hit": False}
            for n in NS:
                r.update({f"hit{n}": False, f"hit{n}_nt": False, f"max_ratio{n}": 0.0, f"best_doc{n}": None})
            res.append(r)
        for n in NS:
            for (i, _) in shared_nt[n]:
                res[i][f"hit{n}_nt"] = True
            for (i, j), c in shared[n].items():
                ratio = c / max(len(self.grams[n][i]), 1)
                r = res[i]
                r[f"hit{n}"] = True
                if ratio > r[f"max_ratio{n}"]:
                    r[f"max_ratio{n}"], r[f"best_doc{n}"] = ratio, j
        for i, _ in chit:
            res[i]["char50_hit"] = True
        return res


def aggregate(idx, perq):
    """Benchmark-level summary from per-question results."""
    out = {}
    for b in BENCHMARKS + ["all"]:
        rows = [perq[i] for i, q in enumerate(idx.items) if b == "all" or q["id"].startswith(b + "-")]
        out[b] = {
            "n_questions": len(rows),
            **{f"hit{n}": sum(r[f"hit{n}"] for r in rows) for n in NS},
            **{f"hit{n}_nt": sum(r[f"hit{n}_nt"] for r in rows) for n in NS},
            "char50_hit": sum(r["char50_hit"] for r in rows),
            **{f"contam{n}": sum(r[f"max_ratio{n}"] >= CONTAM_RATIO for r in rows) for n in NS},
            **{f"max_ratio{n}": max(r[f"max_ratio{n}"] for r in rows) for n in NS},
            **{f"mean_max_ratio{n}": float(np.mean([r[f"max_ratio{n}"] for r in rows])) for n in NS},
            "max_tfidf": float(max(r["max_tfidf"] for r in rows)),
            "mean_max_tfidf": float(np.mean([r["max_tfidf"] for r in rows])),
        }
    return out


def tfidf_sim(bench_toks, doc_toks):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=lambda t: t + [a + " " + b for a, b in zip(t, t[1:])], sublinear_tf=True)
    vec.fit(bench_toks + doc_toks)
    return (vec.transform(bench_toks) @ vec.transform(doc_toks).T).toarray()


def corpus_report(idx, name, texts):
    toks = [tokens(t) for t in texts]
    shared, shared_nt, chit = idx.scan(toks)
    perq = idx.per_question(shared, shared_nt, chit)
    S = tfidf_sim(idx.toks, toks)
    for i, r in enumerate(perq):
        r["max_tfidf"] = float(S[i].max())
    summ = aggregate(idx, perq)
    summ["_corpus"] = {"name": name, "n_docs": len(texts), "median_tokens": float(np.median([len(t) for t in toks]))}
    return {"summary": summ, "perq": perq, "shared": shared, "chit": chit, "toks": toks, "S": S}


# ---------------------------------------------------------------- main

def synth_detail(idx, syn, hin, synth_q, refs):
    """Per-question detail, judge candidates, shared 8-grams and reverse novelty for one synthetic set."""
    s_toks, S = syn["toks"], syn["S"]
    top = np.argsort(-S, axis=1)[:, :TOP_TFIDF]
    by8 = defaultdict(list)
    for (i, j), c in syn["shared"][8].items():
        by8[i].append((c, j))
    chit = defaultdict(set)
    for i, j in syn["chit"]:
        chit[i].add(j)
    per_question, candidates = [], []
    for i, q in enumerate(idx.items):
        cand = list(dict.fromkeys([int(j) for j in top[i]] + [j for _, j in sorted(by8[i], reverse=True)[:TOP_NGRAM]]
                                  + sorted(chit[i])))
        nb = []
        for j in cand:
            L, sub = lcs(idx.cstr[i], " ".join(s_toks[j]))
            nb.append({"synth_idx": j, "tfidf": round(float(S[i, j]), 4),
                       "shared8": syn["shared"][8].get((i, j), 0), "shared13": syn["shared"][13].get((i, j), 0),
                       "lcs_chars": L, "lcs": sub})
        hb = hin["perq"][i]
        per_question.append({
            "id": q["id"], "n_tokens": len(idx.toks[i]), **syn["perq"][i],
            "hint_hit8": hb["hit8"], "hint_hit13": hb["hit13"], "hint_hit13_nt": hb["hit13_nt"],
            "hint_char50": hb["char50_hit"], "hint_max_ratio8": hb["max_ratio8"],
            "max_lcs_chars": max(x["lcs_chars"] for x in nb), "neighbours": nb,
        })
        candidates.append({"id": q["id"], "benchmark_question": q["text"], "answer": q["answer"],
                           "candidates": [{"synth_idx": x["synth_idx"], "tfidf": x["tfidf"], "shared8": x["shared8"],
                                           "text": synth_q[x["synth_idx"]]} for x in nb]})

    def shared_list(toks_list):
        out = []
        for j, t in enumerate(toks_list):
            dg = idx.doc_grams(t, 8)
            for i in range(len(idx.items)):
                common = idx.grams[8][i] & dg
                if common:
                    out.append({"bench": idx.items[i]["id"], "synth_idx": j,
                                "ngrams": sorted(" ".join(x) for x in common),
                                "template": sorted(" ".join(x) for x in common & idx.template[8][i])})
        return out
    shared_ngrams = {"questions": shared_list(s_toks), "hints": shared_list(hin["toks"])}

    novelty = {}
    for name in ("math", "dapo", "aime_hist"):
        post = defaultdict(set)
        for j, t in enumerate(tokens(x) for x in refs[name]):
            for g in ngrams(t, 13):
                post[g].add(j)
        hits, best = 0, []
        for t in s_toks:
            g = ngrams(t, 13)
            c = Counter(j for x in g for j in post.get(x, ()))
            best.append(max(c.values()) / max(len(g), 1) if c else 0.0)
            hits += bool(c)
        novelty[name] = {"synth_with_13gram_hit": hits, "max_ratio13": float(max(best)),
                         "n_ratio13_ge": int(sum(r >= CONTAM_RATIO for r in best)), "per_synth_max_ratio13": best}
    novelty["benchmarks"] = {f"synth_with_{n}gram_hit": sum(bool(idx.doc_grams(t, n) & idx.post[n].keys())
                                                           for t in s_toks) for n in NS}
    return per_question, candidates, shared_ngrams, novelty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True, nargs="+",
                    help="NAME=PATH (or just PATH, named 'synth') of selected sets (JSONL or veRL parquet), one per model")
    ap.add_argument("--data", default=default_data_dir(), help="dir of the eval sets (default: $DATA_DIR/verl)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    synth_sets = dict(x.split("=", 1) if "=" in x else ("synth", x) for x in args.synth)
    os.makedirs(args.out, exist_ok=True)
    dump = lambda path, obj: json.dump(obj, open(os.path.join(args.out, path), "w"), indent=1, ensure_ascii=False)

    bench = load_benchmarks(args.data)
    refs, ref_info = load_refs()
    idx = Index(bench)
    background = {}
    for name in ("math", "dapo", "aime_hist"):
        for t in refs[name]:
            tk = tokens(t)
            background.setdefault(" ".join(tk), tk)  # exact duplicates across corpora count once
    idx.set_templates(list(background.values()))
    templates = {n: {q["id"]: sorted(" ".join(x) for x in idx.template[n][i])
                     for i, q in enumerate(idx.items) if idx.template[n][i]} for n in NS}
    print(f"benchmarks: {[(b, len(bench[b])) for b in BENCHMARKS]}  synth: {list(synth_sets)}  "
          f"refs: {[(k, len(v)) for k, v in refs.items()]}  {ref_info}")
    print("template n-grams: " + ", ".join(
        f"{n}-gram {len({x for s in idx.template[n] for x in s})} distinct in {len(templates[n])} questions" for n in NS))

    summary, novelty_all = {}, {}
    # --- synthetic questions and hints, one set per model
    for name, path in synth_sets.items():
        synth_q, synth_h = load_synth(path)
        syn = corpus_report(idx, f"{name}/questions", synth_q)
        hin = corpus_report(idx, f"{name}/hints", synth_h)
        summary[f"{name}/questions"], summary[f"{name}/hints"] = syn["summary"], hin["summary"]
        per_question, candidates, shared_ngrams, novelty = synth_detail(idx, syn, hin, synth_q, refs)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        dump(f"{name}/per_question.json", per_question)
        dump(f"{name}/judge_candidates.json", candidates)
        dump(f"{name}/shared_ngrams.json", shared_ngrams)
        dump(f"{name}/synth_novelty.json", novelty)
        novelty_all[name] = {k: {kk: vv for kk, vv in v.items() if kk != "per_synth_max_ratio13"}
                             for k, v in novelty.items()}

    # --- references (full) and size-matched subsamples
    for name, texts in refs.items():
        summary[name] = corpus_report(idx, name, texts)["summary"]
    summary["dapo"]["_corpus"].update(ref_info["dapo"])
    for name in ("math", "dapo"):
        runs = [corpus_report(idx, name, random.Random(seed).sample(refs[name], SUBSAMPLE))["summary"] for seed in SEEDS]
        agg = {}
        for b in BENCHMARKS + ["all"]:
            agg[b] = {k: {"mean": float(np.mean([r[b][k] for r in runs])), "std": float(np.std([r[b][k] for r in runs]))}
                      for k in runs[0][b] if k != "n_questions"}
            agg[b]["n_questions"] = runs[0][b]["n_questions"]
        agg["_corpus"] = {"name": f"{name}_{SUBSAMPLE}x{len(SEEDS)}", "n_docs": SUBSAMPLE,
                          "median_tokens": float(np.mean([r["_corpus"]["median_tokens"] for r in runs]))}
        summary[f"{name}_{SUBSAMPLE}"] = agg

    # --- positive control: does each AIME 2024 row of the reference dataset match an AIME24 question?
    a24 = [i for i, q in enumerate(idx.items) if q["id"].startswith("aime24-")]
    ctrl = []
    for t in refs["aime24_control"]:
        g = idx.doc_grams(tokens(t), 13)
        r, i = max((len(g & idx.grams[13][i]) / max(len(idx.grams[13][i]), 1), i) for i in a24)
        ctrl.append({"ratio13": r, "match": idx.items[i]["id"]})
    summary["aime24_control"]["_detection"] = {
        "n_control": len(ctrl), "n_ratio13_ge": sum(c["ratio13"] >= CONTAM_RATIO for c in ctrl),
        "distinct_matches": len({c["match"] for c in ctrl if c["ratio13"] >= CONTAM_RATIO}), "rows": ctrl}
    print("positive control:", {k: v for k, v in summary["aime24_control"]["_detection"].items() if k != "rows"})

    dump("summary.json", summary)
    dump("synth_novelty.json", novelty_all)
    dump("template_ngrams.json", templates)

    # --- console table
    def row(name, s, b="all"):
        v = s[b]
        g = lambda k: (f"{v[k]['mean']:.1f}" if isinstance(v[k], dict) else f"{v[k]}")
        f = lambda k: (f"{v[k]['mean']:.3f}" if isinstance(v[k], dict) else f"{v[k]:.3f}")
        return (f"{name[:30]:<31}{s['_corpus']['n_docs']:>7}{s['_corpus']['median_tokens']:>7.0f}{g('hit13'):>7}"
                f"{g('hit13_nt'):>7}{g('hit8'):>7}{g('hit8_nt'):>7}{g('char50_hit'):>7}{g('contam13'):>7}{g('contam8'):>7}"
                f"{f('max_ratio13'):>8}{f('max_ratio8'):>8}{f('max_tfidf'):>8}{f('mean_max_tfidf'):>8}")
    print(f"\n{'corpus':<31}{'docs':>7}{'medtok':>7}{'hit13':>7}{'nt13':>7}{'hit8':>7}{'nt8':>7}{'ch50':>7}{'c13':>7}"
          f"{'c8':>7}{'max13':>8}{'max8':>8}{'maxTF':>8}{'meanTF':>8}   (over all {len(idx.items)} benchmark questions)")
    for k, s in summary.items():
        print(row(k, s))
    for b in BENCHMARKS:
        print(f"\n[{b}]")
        for k in summary:
            print(row(k, summary[k], b))
    print("\nnovelty:", json.dumps(novelty_all, indent=1))


if __name__ == "__main__":
    main()
