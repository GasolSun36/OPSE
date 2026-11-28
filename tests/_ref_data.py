"""The data of the reference hN run, for the tests that compare with it (not part of the repository).

OPSE_REF_DATA points to a data dir with the layout a full pipeline run writes into DATA_DIR (plus the selection
scores, which the pipeline writes to $OUT_DIR/filt, and the original run's compacted evaluation results):

  prompts/GENRL_HINT_NOANS.parquet               stage 1 train file
  banks/hN30_i4.raw.jsonl, banks/hN30_i4.jsonl   stage 2b bank before / after the simple filters (+ .simple_filter.json)
  verl/syn_hN_i4/train.parquet                   stage 2b bank parquet
  filt/score_kl_hN/shard<i>.jsonl                stage 3 KL scores (KL_TOKENS=10)
  verl/syn_hN/{train.parquet,rows.txt}           stage 3 selection (the stage-4 training set)
  verl/{amc23,aime24,aime25,hmmt25,amc23+aime24+aime25+hmmt25}/val.parquet
                                                 the eval sets as scripts/setup/download_eval_data.py writes them
  reference/base_38k.json, reference/hN_38k.json the original run's 38k evals (base model; EAD run, steps 10..200),
                                                 compacted by opse.eval.compact (read through EVAL_REF_DIR)
  reference/seed_manifest.json                   the original copy of opse/eval/seed_manifest.json

A test that needs one of these files skips when the variable is unset or the file is missing. The eval sets are also
found where the download script puts them by default (<repository>/data/verl) or in $DATA_DIR/verl.
"""
import os
import sys
import unittest

REF_DATA = os.environ.get("OPSE_REF_DATA", "")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SETS = ["amc23", "aime24", "aime25", "hmmt25", "amc23+aime24+aime25+hmmt25"]


def ref(*parts):
    """Path of a reference file (a path that does not exist when OPSE_REF_DATA is unset)."""
    return os.path.join(REF_DATA or "<OPSE_REF_DATA unset>", *parts)


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise unittest.SkipTest(msg)


def need_ref(*paths, skip=_skip):
    """Skip (through `skip`) unless OPSE_REF_DATA is set and every path exists; return the first path."""
    if not REF_DATA:
        skip("OPSE_REF_DATA not set (the reference run's synthetic data, not included)")
    for p in paths:
        if not os.path.exists(p):
            skip(f"missing {p} (OPSE_REF_DATA={REF_DATA})")
    return paths[0] if paths else REF_DATA


def eval_sets_dir():
    """A verl dir holding the five downloaded eval sets <dir>/<name>/val.parquet: the first of $DATA_DIR/verl,
    <repository>/data/verl and $OPSE_REF_DATA/verl that has all five, else None."""
    for d in (os.environ.get("DATA_DIR"), os.path.join(ROOT, "data"), REF_DATA):
        if d and all(os.path.isfile(os.path.join(d, "verl", n, "val.parquet")) for n in EVAL_SETS):
            return os.path.join(d, "verl")
    return None


def need_eval_sets(skip=_skip):
    """The verl dir of eval_sets_dir(), or skip (through `skip`) when the eval sets are nowhere to be found."""
    d = eval_sets_dir()
    if d is None:
        skip("eval sets not downloaded (python scripts/setup/download_eval_data.py; or OPSE_REF_DATA/verl)")
    return d


def launcher_data_dir(td, train=("syn_hN",)):
    """A DATA_DIR for the launcher tests under `td`: the five eval sets (symlinks to the downloaded files when
    eval_sets_dir() finds them, else empty placeholder files) plus, for each name in `train`, a placeholder
    verl/<name>/train.parquet (a link to an eval parquet, or an empty file). The launchers only check that these
    files exist; the dry runs and the stubbed cells never read them (a test that reads one uses need_eval_sets)."""
    d = os.path.join(td, "launcher_data")
    verl = os.path.join(d, "verl")
    if os.path.isdir(verl):
        return d
    src = eval_sets_dir()
    for name in EVAL_SETS:
        os.makedirs(os.path.join(verl, name))
        f = os.path.join(verl, name, "val.parquet")
        if src:
            os.symlink(os.path.join(src, name, "val.parquet"), f)
        else:
            open(f, "w").close()
    for name in train:
        os.makedirs(os.path.join(verl, name))
        f = os.path.join(verl, name, "train.parquet")
        if src:
            os.symlink(os.path.join(src, "aime24", "val.parquet"), f)
        else:
            open(f, "w").close()
    return d
