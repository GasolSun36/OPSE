"""Filtered (problem, hint) bank -> veRL training parquet for the selection and distillation stages.

Same schema as E2-OPSD's DeepMath parquets: problem -> ``prompt`` and ``extra_info.problem``; hint ->
``extra_info.solution``, which the distillation teacher sees as its reference block
(privileged_text_mode=solution_only). There is no verified answer, so ``reward_model.ground_truth`` is empty: the
reward only feeds logging for distillation.

``data_source`` is the dataset name, which must start with ``syn_``: the selection scorer and the distillation
trainer give the student of a ``syn_*`` row the evaluation prompt (see opse.common.prompts).

    python -m opse.bank.build_parquet --bank data/banks/hN30_i4.jsonl --name syn_hN_i4

writes ``$DATA_DIR/verl/<name>/train.parquet`` (``DATA_DIR`` from env.sh, else ``<repo>/data``). Run it in the
distillation env: the reference run's parquet (md5 5656ea19a9c33feddf615d13ca532844) was written with pandas 3.0.3 /
pyarrow 25.0.0, and other versions change the parquet metadata bytes (not the content).
"""
import argparse
import json
import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def bank_to_records(rows, name):
    """veRL rows for a bank; the row index (as a string) is extra_info.index."""
    out = []
    for i, r in enumerate(rows):
        q, h = r["problem"].strip(), (r.get("hint") or r.get("solution") or "").strip()
        out.append({"prompt": [{"role": "user", "content": q}],
                    "reward_model": {"ground_truth": "", "style": "rule-lighteval/MATH_v2"},
                    "data_source": name, "ability": "MATH",
                    "extra_info": {"index": str(i), "problem": q, "solution": h}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bank", required=True, help="filtered bank jsonl (output of opse.bank.simple_filter)")
    ap.add_argument("--name", required=True, help="dataset name = data_source; must start with syn_")
    ap.add_argument("--data_dir", default=os.environ.get("DATA_DIR") or os.path.join(_REPO, "data"),
                    help="writes <data_dir>/verl/<name>/train.parquet (default: $DATA_DIR)")
    a = ap.parse_args(argv)
    if not a.name.startswith("syn_"):
        ap.error(f"--name must start with syn_ (the student prompt is chosen by that prefix), got {a.name!r}")
    import pandas as pd
    with open(a.bank) as f:
        rows = [json.loads(l) for l in f]
    d = pd.DataFrame(bank_to_records(rows, a.name))
    path = os.path.join(a.data_dir, "verl", a.name, "train.parquet")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d.to_parquet(path + ".tmp")           # then rename: an interrupted build leaves no partial parquet behind
    os.replace(path + ".tmp", path)
    print(f"wrote {len(d)} rows to {path}")


if __name__ == "__main__":
    main()
