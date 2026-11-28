#!/usr/bin/env python3
"""Download the four evaluation benchmarks and write them, in the veRL format, under DATA_DIR.

The repository ships no data. Stage 4 (its veRL val_dataset) and stage 5 (the 38k evaluation) read these files:

  $DATA_DIR/verl/amc23/val.parquet                         83 problems (AMC 12, 2022 and 2023)
  $DATA_DIR/verl/aime24/val.parquet                        30 problems
  $DATA_DIR/verl/aime25/val.parquet                        30 problems
  $DATA_DIR/verl/hmmt25/val.parquet                        30 problems
  $DATA_DIR/verl/amc23+aime24+aime25+hmmt25/val.parquet    the four concatenated in this order (173 rows)

Sources (Hugging Face datasets, pinned revisions):
  AMC23, AIME24, AIME25  Leyiii/RLCSD, file amc23+aime24+aime25/val.parquet (143 rows, already in the veRL format),
                         split by data_source with the row order kept
  HMMT25                 MathArena/hmmt_feb_2025, file data/train-00000-of-00001.parquet (30 rows), converted to the
                         veRL format row by row (question and answer unchanged)

Every file is then verified: its row count, a content hash (sha256 of the rows as canonical JSON, independent of the
pandas / pyarrow versions and of the parquet bytes), and, per benchmark, the seed_manifest_hash that the evaluation
records for it (opse/eval/seed_manifest.json). The files are written to a temp dir and moved into place only once
all of them verify, so a mismatch leaves DATA_DIR unchanged.

  python scripts/setup/download_eval_data.py                 # into $DATA_DIR/verl (default <repository>/data/verl)
  python scripts/setup/download_eval_data.py --out DIR       # into DIR/verl
  python scripts/setup/download_eval_data.py --verify        # only verify the files already there (no network)
  python scripts/setup/download_eval_data.py --force         # rebuild even if the files already verify
  python scripts/setup/download_eval_data.py --rlcsd-file F1 --hmmt-file F2   # from local copies of the two source
                                                                               # files (no network)

Needs Python >= 3.8 with huggingface_hub (not needed with --rlcsd-file / --hmmt-file or --verify), pandas and pyarrow:
any of the repository's two environments, or a plain Python with these packages. The usual Hugging Face variables
apply (HF_ENDPOINT, HF_HOME / HF_HUB_CACHE, HF_TOKEN); HF_HUB_OFFLINE is ignored, as in download_models.sh.
DATA_DIR is resolved as in env.sh (an exported DATA_DIR or env.local.sh; a relative path is relative to the
repository).
Exit: 0 = all five files present and verified; 1 = a file does not verify (or a download failed); 2 = usage error.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from opse.eval.manifest import PACKAGED as SEED_MANIFEST, benchmark_seed_manifest_hash   # noqa: E402

COLUMNS = ["prompt", "reward_model", "data_source", "ability", "extra_info"]
BENCHMARKS = ["amc23", "aime24", "aime25", "hmmt25"]
COMBINED = "+".join(BENCHMARKS)

RLCSD = {"repo": "Leyiii/RLCSD", "file": "amc23+aime24+aime25/val.parquet",
         "revision": "33d7de919af5b03257ff92c30303fddf9afdda4a", "rows": 143}
HMMT = {"repo": "MathArena/hmmt_feb_2025", "file": "data/train-00000-of-00001.parquet",
        "revision": "6fdc4277120810ff75aa22d2d5489b91f7a262a1", "rows": 30}

# name -> (rows, sha256 of the canonical JSON rows; see content_hash)
EXPECTED = {
    "amc23": (83, "44febb3363155cb6c20a8fdabfd7c7ff5089f2bb23da6f5bb9dc43fda0a300b9"),
    "aime24": (30, "6ea3ee676b0a21a2c8c48017c884f6719dba56f9c5f1bacbf7e89e8b8b1c72b1"),
    "aime25": (30, "7b11374d174708898e4dda87eb6668dc9204a050ebb3088e177041d180670232"),
    "hmmt25": (30, "d57a3f3cac6f44a921fa8beb73b7f75697e0212d41e2379640ec3fccb7e10a0f"),
    COMBINED: (173, "24862a567a25dea9f76d849e93cc26e5c680379c4114543c1eed65b017e2114a"),
}

SOURCES = f"""Sources and licenses (the files are downloaded from their sources, not redistributed by this repository):
  AMC23, AIME24, AIME25: https://huggingface.co/datasets/{RLCSD['repo']} (revision {RLCSD['revision']},
    file {RLCSD['file']}), compiled from AI-MO/aimo-validation-amc (AMC23: 83 AMC 12 problems from 2022 and 2023
    with integer answers), math-ai/aime24 (AIME24) and opencompass/AIME2025 (AIME25). RLCSD data: MIT. AMC23 and
    AIME24 as compiled by AI-MO and math-ai: Apache License 2.0. AIME25 as compiled by OpenCompass: MIT.
  HMMT25: https://huggingface.co/datasets/{HMMT['repo']} (revision {HMMT['revision']},
    file {HMMT['file']}), converted to the veRL format without changing questions or answers.
    HMMT February 2025 (Harvard-MIT Mathematics Tournament, distributed by MathArena): CC BY-NC-SA 4.0
    (non-commercial, share-alike). Neither MathArena nor HMMT endorses this project."""


def default_data_dir():
    """DATA_DIR as env.sh resolves it (exported DATA_DIR, env.local.sh, default <repository>/data)."""
    try:
        p = subprocess.run(["bash", "-c", 'source "$1/env.sh" >/dev/null 2>&1 && printf %s "$DATA_DIR"', "_", REPO],
                           capture_output=True, text=True, timeout=60)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    d = os.environ.get("DATA_DIR") or "data"
    return d if os.path.isabs(d) else os.path.join(REPO, d)


def path_of(verl_dir, name):
    return os.path.join(verl_dir, name, "val.parquet")


def read_rows(path):
    """The rows of a veRL parquet as plain Python values (pyarrow Table.to_pylist over COLUMNS, in file order)."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    cols = [c for c in t.column_names if not c.startswith("__index_level_")]
    if sorted(cols) != sorted(COLUMNS):
        raise ValueError(f"{path}: columns {cols}, expected {COLUMNS}")
    return t.select(COLUMNS).to_pylist()


def content_hash(rows):
    """sha256 of the rows as canonical JSON (sorted keys, no whitespace, UTF-8): the same for the same rows whatever
    the pandas / pyarrow versions that wrote or read the file."""
    text = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(verl_dir, quiet=False):
    """List of problems of the five files under verl_dir (empty = all verify)."""
    with open(SEED_MANIFEST) as fh:
        smh = json.load(fh)["seed_manifest_hash"]
    problems = []
    for name, (n, h) in EXPECTED.items():
        f = path_of(verl_dir, name)
        if not os.path.isfile(f):
            problems.append(f"{f}: missing")
            continue
        try:
            rows = read_rows(f)
        except Exception as e:                      # unreadable / wrong columns
            problems.append(f"{f}: {e}")
            continue
        got = content_hash(rows)
        bad = []
        if len(rows) != n:
            bad.append(f"{len(rows)} rows, expected {n}")
        if got != h:
            bad.append(f"content sha256 {got}, expected {h}")
        if name in smh and benchmark_seed_manifest_hash(rows) != smh[name]:
            bad.append("seed_manifest_hash differs from opse/eval/seed_manifest.json")
        problems += [f"{f}: {b}" for b in bad]
        if not bad and not quiet:
            print(f"  ok  {name:28s} {n:4d} rows  sha256 {got[:16]}..")
    return problems


def hmmt_to_verl(src_rows):
    """MathArena/hmmt_feb_2025 rows (problem_idx, problem, answer, problem_type) -> veRL rows, in file order."""
    return [{"prompt": [{"content": r["problem"], "role": "user"}],
             "reward_model": {"ground_truth": str(r["answer"]), "style": "rule-lighteval/MATH_v2"},
             "data_source": "hmmt25", "ability": "MATH",
             "extra_info": {"index": i, "problem": r["problem"]}} for i, r in enumerate(src_rows)]


def build(rlcsd_file, hmmt_file, verl_dir):
    """Write the five parquets under verl_dir from the two source files."""
    import pandas as pd
    import pyarrow.parquet as pq
    src = pd.read_parquet(rlcsd_file)
    if sorted(src["data_source"].unique()) != sorted(BENCHMARKS[:3]):
        raise ValueError(f"{rlcsd_file}: data sources {sorted(src['data_source'].unique())}, expected {BENCHMARKS[:3]}")
    frames = {ds: src[src["data_source"] == ds].reset_index(drop=True)[COLUMNS] for ds in BENCHMARKS[:3]}
    frames["hmmt25"] = pd.DataFrame(hmmt_to_verl(pq.read_table(hmmt_file).to_pylist()), columns=COLUMNS)
    frames[COMBINED] = pd.concat([frames[ds] for ds in BENCHMARKS], ignore_index=True)
    for name, df in frames.items():
        os.makedirs(os.path.dirname(path_of(verl_dir, name)), exist_ok=True)
        df.to_parquet(path_of(verl_dir, name), index=False)


def download(cache_dir=None):
    """Local paths of the two source files at their pinned revisions (Hugging Face cache)."""
    os.environ.pop("HF_HUB_OFFLINE", None)          # read by huggingface_hub at import time
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is not installed: use one of the repository's envs, pip install huggingface_hub, or "
                 "pass local copies with --rlcsd-file / --hmmt-file")
    out = []
    for s in (RLCSD, HMMT):
        print(f"downloading {s['repo']} @ {s['revision'][:12]}: {s['file']}")
        out.append(hf_hub_download(s["repo"], s["file"], repo_type="dataset", revision=s["revision"],
                                   cache_dir=cache_dir))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", metavar="DIR", help="data dir; the files go to DIR/verl (default: DATA_DIR of env.sh)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the files already verify")
    ap.add_argument("--verify", action="store_true", help="only verify the existing files (no download)")
    ap.add_argument("--rlcsd-file", metavar="F", help=f"local copy of {RLCSD['repo']}/{RLCSD['file']}")
    ap.add_argument("--hmmt-file", metavar="F", help=f"local copy of {HMMT['repo']}/{HMMT['file']}")
    ap.add_argument("--cache-dir", metavar="D", help="Hugging Face cache dir for the download (default: HF_HUB_CACHE)")
    a = ap.parse_args()
    if bool(a.rlcsd_file) != bool(a.hmmt_file):
        ap.error("--rlcsd-file and --hmmt-file go together")
    if a.verify and (a.force or a.rlcsd_file):
        ap.error("--verify takes neither --force nor source files")

    data_dir = os.path.abspath(a.out) if a.out else default_data_dir()
    verl_dir = os.path.join(data_dir, "verl")
    print(SOURCES)
    print(f"target: {verl_dir}")

    if a.verify or not a.force:
        problems = check(verl_dir, quiet=True)
        if not problems:
            check(verl_dir)
            print("all five eval files present and verified" + ("" if a.verify else " (nothing to do; --force rebuilds)"))
            return 0
        if a.verify:
            print("\n".join(["NOT VERIFIED:"] + ["  " + p for p in problems]))
            return 1

    if a.rlcsd_file:
        rlcsd_file, hmmt_file = a.rlcsd_file, a.hmmt_file
    else:
        try:
            rlcsd_file, hmmt_file = download(a.cache_dir)
        except Exception as e:
            print(f"download failed: {e!r}", file=sys.stderr)
            return 1
    os.makedirs(data_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".eval_sets.", dir=data_dir)
    try:
        build(rlcsd_file, hmmt_file, tmp)
        problems = check(tmp)
        if problems:
            print("\n".join(["NOT VERIFIED (nothing written to the target):"] + ["  " + p for p in problems]))
            return 1
        for name in EXPECTED:
            dst = path_of(verl_dir, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(path_of(tmp, name), dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote and verified the five eval files under {verl_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
