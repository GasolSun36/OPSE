"""Ask-to-Distill's cheap question filters on a deduplicated (problem, hint) bank.

Runs between the bank (``opse.bank.build_bank``) and the veRL parquet (``opse.bank.build_parquet``). The
problem goes through Ask-to-Distill's own code (``opse.bank.ask2distill.filter.math_filter``):

* ``comp_filter`` (format gate): <think> tags, cut at the first triple newline, 80..2000 characters, ``answer:`` or
  ``\\boxed`` in the question (answer leak), "Problem <n>" lines, token-set Jaccard > 0.7 against the questions kept
  so far;
* ``strong_filter`` (quality filter): salvage (cut trailing meta-commentary), then reject degenerate, broken or
  not-a-question text. The kept problem is the salvaged text.

The hint is not a question, so the answer-leak rules do not apply to it; it is only rejected for <think> tags or a
token loop (``hint_reason``). Bank order is kept, because the distillation reads the training rows in file order.

Pure Python and deterministic.

    python -m opse.bank.simple_filter --bank data/banks/hN30_i4.raw.jsonl --out data/banks/hN30_i4.jsonl

Writes ``--out`` and ``<out>.simple_filter.json`` (row counts and rejection reasons; its ``bank`` field is the
``--bank`` argument as given).
"""
import argparse
import json
import re
from collections import Counter

from opse.bank.ask2distill.filter.math_filter import comp_filter, strong_filter


def hint_reason(h):
    """Rejection reason for a hint ('hint_think_tag' / 'hint_token_loop'), or None."""
    if "<think>" in h or "</think>" in h:
        return "hint_think_tag"
    if re.search(r"(\S+ )\1{5,}", h):
        return "hint_token_loop"
    return None


def filter_rows(rows):
    """Apply the filters to bank rows in order. Returns (kept rows with the salvaged problem, reason counter).

    ``comp_filter`` appends every problem that passes the format gate to the Jaccard pool, even if ``strong_filter``
    or the hint check rejects the row afterwards; that is Ask-to-Distill's pool semantics and is kept."""
    norms, keep, why = [], [], Counter()
    for r in rows:
        q, reason = comp_filter(r["problem"], norms)
        if q is not None:
            q, tag = strong_filter(q)
            reason = None if q is not None else tag
            if q is not None and tag == "salvaged":
                why["(kept, salvaged)"] += 1
        if reason is None:
            reason = hint_reason(r.get("solution") or r.get("hint") or "")
        if reason:
            why[reason] += 1
            continue
        keep.append(dict(r, problem=q))
    return keep, why


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bank", required=True, help="deduplicated bank jsonl (<bank>.raw.jsonl)")
    ap.add_argument("--out", required=True, help="filtered bank jsonl (<bank>.jsonl)")
    a = ap.parse_args(argv)
    with open(a.bank) as f:
        rows = [json.loads(l) for l in f]
    keep, why = filter_rows(rows)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    st = dict(bank=a.bank, n=len(rows), kept=len(keep), reasons=dict(why.most_common()))
    with open(a.out + ".simple_filter.json", "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
