"""CPU tests of scripts/run_pipeline.sh in DRY_RUN=1 mode (no GPU, no env activation, nothing run):

  * from a DATA_DIR that holds only the eval sets (placeholders of the five files scripts/setup/download_eval_data.py
    writes) it exits 0 and plans every stage: generator RL, harvest, bank, selection (KL on 512-token student samples:
    KL_TOKENS=512), distillation (DISTILL_METHOD=opsd by default, run syn_opsd_hN);
  * without the eval sets a dry run reports them (exit 0) and a real run exits 2 before anything else runs; with
    stage 4 done and EVAL=none they are not needed;
  * EVAL=local plans the base model's eval before the steps' (EVAL_BASE=0 skips it);
  * DISTILL_METHOD=ead / eopd plan the same stages 1-3 and stage 4 with that method (runs syn_ead_hN / syn_eopd_hN);
    a bad DISTILL_METHOD is refused (exit 2);
  * a RUN whose pipeline_settings.txt records other settings is refused (exit 2);
  * the selection is shared by the methods of one TAG and keeps its settings: a second method with another
    KL_TOKENS than its selection_settings.txt (finished selection or one still being built) is refused (exit 2); a
    selection without that file is checked against the kl_tokens of its scores;
  * (not a dry run) while stages 1-3 still have to run, a live owner of the selection lock makes a second
    pipeline exit 1 before anything else; a finished selection needs no lock;
  * KL_TOKENS=all is recorded and passed on as 0 (KL over full responses); a bad KL_TOKENS is refused (exit 2);
  * with the bank parquet verl/syn_hN_i4/train.parquet in DATA_DIR, stages 1-2 are done and selection still runs;
  * with the selection verl/syn_hN/{rows.txt,train.parquet} in DATA_DIR (and no bank), stages 1-3 are skipped, the
    embedding model is not required, and only the distillation is planned;
  * TAG appends its suffix to every name; a bad TAG is refused (exit 2);
  * stage 3 gets every setting explicitly: KL_DIR / STAGES / SHARDS / NSH exported by the caller do not leak in;
  * nothing is written to DATA_DIR, OUT_DIR or LOG_DIR.

    PYTHONPATH=$OPSE_ROOT <any python with pytest> -m pytest -q tests/test_pipeline_dry_run.py
    (also runnable as python tests/test_pipeline_dry_run.py)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "run_pipeline.sh")
EVAL_SETS = ["amc23", "aime24", "aime25", "hmmt25", "amc23+aime24+aime25+hmmt25"]


def _data_dir(td, eval_sets=True):
    """A DATA_DIR holding only the eval sets (empty placeholder files: the pipeline only checks that they exist)."""
    d = os.path.join(td, "data")
    os.makedirs(d, exist_ok=True)
    for n in EVAL_SETS if eval_sets else []:
        os.makedirs(os.path.join(d, "verl", n), exist_ok=True)
        open(os.path.join(d, "verl", n, "val.parquet"), "w").close()
    return d


def _listing(*dirs):
    out = []
    for d in dirs:
        for r, ds, fs in os.walk(d):
            out += [os.path.join(r, x) for x in ds + fs]
    return sorted(out)


def _run(td, data, extra=None):
    env = dict(os.environ, DRY_RUN="1", DATA_DIR=data, OUT_DIR=os.path.join(td, "out"),
               CKPT_DIR=os.path.join(td, "ckpt"), GEN_OUT=os.path.join(td, "gen_out"),
               LOG_DIR=os.path.join(td, "logs"), EMB_MODEL=os.path.join(td, "no_emb_model"),
               BASE_MODEL=os.path.join(td, "no_base_model"))
    for k in ("TAG", "KL_TOKENS", "DISTILL_METHOD"):
        env.pop(k, None)
    env.update(extra or {})
    before = _listing(data, td)
    p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
    assert _listing(data, td) == before, "a dry run wrote files"
    return p


def _cmds(out):
    return [l.strip()[2:] for l in out.splitlines() if l.startswith("    + ")]


def test_bash_syntax():
    p = subprocess.run(["bash", "-n", SCRIPT], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_dry_run_full_recipe():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        p = _run(td, data)
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        stages = ["stage1_generator_rl.sh e2hN_i4", "stage2_harvest.sh", "stage2_bank.sh", "stage3_select.sh",
                  "stage4_distill.sh"]
        assert len(cmds) == len(stages), cmds
        for c, s in zip(cmds, stages):
            assert s in c, (c, s)
        assert "BANK=hN30_i4 DS=syn_hN_i4 " in cmds[2]
        out = os.path.join(td, "out")
        assert (f"DATA={data}/verl/syn_hN_i4/train.parquet TAG=hN KL_DIR={out}/filt/score_kl_hN STAGES='kl pick' "
                f"SHARDS= NSH= NAME=syn_hN KL_TOKENS=512 bash ") in cmds[3], cmds[3]
        assert "settings: distill_method=opsd kl_tokens=512\n" in p.stdout
        assert "KL on 4 student samples per row, each generated for only 512 tokens" in p.stdout
        assert "/filt/score_kl_hN -> the 1600 smallest KL -> " in p.stdout
        assert "DISTILL_METHOD=opsd RUN=syn_opsd_hN TRAIN_DATASET=syn_hN TOTAL_STEPS=200 " in cmds[4], cmds[4]
        assert "stage 4 (OPSD syn_opsd_hN)" in p.stdout
        assert "EMB_MODEL" in p.stdout and "not requested" in p.stdout and "DONE" in p.stdout
        assert "eval sets missing" not in p.stdout


def test_eval_sets_required():
    """The eval sets (stage 4's val_dataset, stage 5) are checked at start: a dry run reports them, a real run exits 2
    before taking any lock or writing anything; with stage 4 done and EVAL=none they are not needed."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td, eval_sets=False)
        p = _run(td, data)
        assert p.returncode == 0 and len(_cmds(p.stdout)) == 5, p.stdout + p.stderr
        assert f"eval sets missing ({data}/verl/amc23/val.parquet " in p.stdout, p.stdout
        assert "run python scripts/setup/download_eval_data.py" in p.stdout
        # a real run: the selection exists and the base model has a config, so the eval-set check is what stops it
        for f in ("rows.txt", "train.parquet"):
            _write(os.path.join(data, "verl", "syn_hN", f), "")
        model = os.path.join(td, "base_model")
        _write(os.path.join(model, "config.json"), "{}")
        env = dict(os.environ, DATA_DIR=data, OUT_DIR=os.path.join(td, "out"), CKPT_DIR=os.path.join(td, "ckpt"),
                   GEN_OUT=os.path.join(td, "gen_out"), LOG_DIR=os.path.join(td, "logs"), BASE_MODEL=model,
                   EMB_MODEL=os.path.join(td, "no_emb_model"), DISTILL_ACTIVATE="exit 1")
        for k in ("TAG", "KL_TOKENS", "DRY_RUN", "DISTILL_METHOD", "EVAL"):
            env.pop(k, None)
        p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "eval sets missing" in p.stdout and "distillation env" not in p.stdout, \
            p.stdout + p.stderr
        assert not os.path.exists(os.path.join(td, "out"))                        # no settings recorded
        assert not os.path.exists(os.path.join(td, "logs", "pipeline", ".pipeline_syn_opsd_hN.lock"))
        # stage 4 done, no eval requested: not needed (the run goes on to the env check)
        _write(os.path.join(td, "out", "syn_opsd_hN", "hf", "step-200", ".merged"), "")
        p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "eval sets missing" not in p.stdout and "distillation env" in p.stdout, \
            p.stdout + p.stderr
        p = subprocess.run(["bash", SCRIPT], env=dict(env, EVAL="local"), capture_output=True, text=True)
        assert p.returncode == 2 and "eval sets missing" in p.stdout, p.stdout + p.stderr


def test_dry_run_eval_local():
    """EVAL=local: the base model is evaluated first (once; EVAL_BASE=0 skips it), then EVAL_STEPS of the run."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        p = _run(td, data, {"EVAL": "local"})
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        assert len(cmds) == 7 and cmds[5].endswith("/scripts/stage5_eval.sh base"), cmds
        steps = " ".join(str(s) for s in range(10, 201, 10))       # every merged checkpoint, as in the paper
        assert cmds[6].endswith(f"/scripts/stage5_eval.sh syn_opsd_hN {steps}"), cmds
        assert f"| eval local [base {steps}]" in p.stdout and "base model" in p.stdout
        p = _run(td, data, {"EVAL": "local", "EVAL_BASE": "0", "EVAL_STEPS": "200"})
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        assert len(cmds) == 6 and cmds[5].endswith("/scripts/stage5_eval.sh syn_opsd_hN 200"), cmds
        assert "base model not evaluated (EVAL_BASE=0)" in p.stdout
        p = _run(td, data, {"EVAL": "local", "EVAL_BASE": "yes"})
        assert p.returncode == 2 and "EVAL_BASE must be 0 or 1" in p.stderr, p.stdout + p.stderr


def test_dry_run_with_bank_parquet():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        os.makedirs(os.path.join(data, "verl", "syn_hN_i4"))
        open(os.path.join(data, "verl", "syn_hN_i4", "train.parquet"), "w").close()
        p = _run(td, data)
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        assert len(cmds) == 2 and "stage3_select.sh" in cmds[0] and "stage4_distill.sh" in cmds[1], cmds
        assert "stages 1-2 (generator RL, harvest, bank): done" in p.stdout
        assert "EMB_MODEL" not in p.stdout


def test_dry_run_with_selection_only():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        os.makedirs(os.path.join(data, "verl", "syn_hN"))
        for f in ("rows.txt", "train.parquet"):
            open(os.path.join(data, "verl", "syn_hN", f), "w").close()
        p = _run(td, data)
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        assert len(cmds) == 1 and "DISTILL_METHOD=opsd RUN=syn_opsd_hN TRAIN_DATASET=syn_hN " in cmds[0], cmds
        assert f"stages 1-2 (generator RL, harvest, bank): not needed (selection {data}/verl/syn_hN exists)" in p.stdout
        assert f"stage 3 (selection): done ({data}/verl/syn_hN)" in p.stdout
        assert "EMB_MODEL" not in p.stdout


def test_dry_run_kl_tokens():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        for k in ("0", "all"):
            p = _run(td, data, {"KL_TOKENS": k})
            assert p.returncode == 0, p.stdout + p.stderr
            cmds = _cmds(p.stdout)
            assert "NAME=syn_hN KL_TOKENS=0 bash " in cmds[3] and "settings: distill_method=opsd kl_tokens=0\n" in p.stdout
            assert "KL over full student responses" in p.stdout
        for bad in ("1", "ten", "01", "-5"):
            p = _run(td, data, {"KL_TOKENS": bad})
            assert p.returncode == 2 and f"KL_TOKENS must be 0, all or an integer >= 2 (got '{bad}')" in p.stderr, \
                p.stdout + p.stderr


def test_stage3_settings_do_not_leak():
    """A KL_DIR / STAGES / SHARDS / NSH left in the environment by a standalone stage-3 run must not reach the
    pipeline's stage 3: its command sets them, and stage3_select.sh (dry run) then uses the pipeline's values."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        leak = dict(KL_DIR=os.path.join(td, "other_scores"), STAGES="pick", SHARDS="3", NSH="7")
        p = _run(td, data, dict(leak, TAG="b"))
        assert p.returncode == 0, p.stdout + p.stderr
        c = _cmds(p.stdout)[3]
        assert f"KL_DIR={td}/out/filt/score_kl_hN_b STAGES='kl pick' SHARDS= NSH= " in c, c
        env = dict(os.environ, DRY_RUN="1", OUT_DIR=os.path.join(td, "out"), DATA_DIR=data,
                   LOG_DIR=os.path.join(td, "logs"), GPUS="0", **leak)
        env.pop("KL_TOKENS", None)
        q = subprocess.run(["bash", "-c", c], env=env, capture_output=True, text=True)
        if q.returncode == 2 and "DISTILL_ACTIVATE" in q.stderr:
            return                                     # no distillation env: the command check above stands
        assert q.returncode == 0, q.stdout + q.stderr
        assert f"| scores {td}/out/filt/score_kl_hN_b | kl_tokens 512 " in q.stdout, q.stdout
        assert sum("opse.select.score_kl" in l for l in q.stdout.splitlines()) == 48
        assert "opse.select.pick" in q.stdout and "other_scores" not in q.stdout


def test_dry_run_tag():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        p = _run(td, data, {"TAG": "b"})
        assert p.returncode == 0, p.stdout + p.stderr
        cmds = _cmds(p.stdout)
        assert "stage1_generator_rl.sh e2hN_i4_b" in cmds[0]
        assert "BANK=hN30_i4_b DS=syn_hN_i4_b " in cmds[2]
        assert "TAG=hN_b " in cmds[3] and " NAME=syn_hN_b " in cmds[3]
        assert "DISTILL_METHOD=opsd RUN=syn_opsd_hN_b TRAIN_DATASET=syn_hN_b " in cmds[4]
        p = _run(td, data, {"TAG": "a-b"})
        assert p.returncode == 2 and "TAG must be letters/digits only" in p.stderr, p.stdout + p.stderr


def test_dry_run_methods():
    """DISTILL_METHOD picks stage 4's method and run name; stages 1-3 (and their names) are the same."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        base = _cmds(_run(td, data).stdout)
        for m, name in (("opsd", "OPSD"), ("ead", "EAD"), ("eopd", "OPSD + EOPD")):
            p = _run(td, data, {"DISTILL_METHOD": m})
            assert p.returncode == 0, p.stdout + p.stderr
            cmds = _cmds(p.stdout)
            assert cmds[:4] == base[:4], (cmds, base)
            assert f"DISTILL_METHOD={m} RUN=syn_{m}_hN TRAIN_DATASET=syn_hN TOTAL_STEPS=200 EVAL=none bash " in cmds[4]
            assert cmds[4].endswith("/scripts/stage4_distill.sh"), cmds[4]
            assert f"settings: distill_method={m} kl_tokens=512\n" in p.stdout and f"stage 4 ({name} syn_{m}_hN)" in p.stdout
            assert f"distillation syn_{m}_hN ({name})" in p.stdout
            # the planned stage-4 command, run as a dry run itself, renders that method's config
            env = dict(os.environ, DRY_RUN="1", DATA_DIR=data, OUT_DIR=os.path.join(td, "out"),
                       LOG_DIR=os.path.join(td, "logs"), BASE_MODEL=os.path.join(td, "no_base_model"), TMPDIR=td)
            q = subprocess.run(["bash", "-c", cmds[4]], env=env, capture_output=True, text=True)
            assert q.returncode == 0, q.stdout + q.stderr
            assert f"stage 4 (distillation, {name} = DISTILL_METHOD {m}): syn_{m}_hN on syn_hN" in q.stdout, q.stdout
        for bad in ("EAD", "grpo", "e2opsd", ""):
            p = _run(td, data, {"DISTILL_METHOD": bad})
            if bad == "":                                  # empty = unset: the default
                assert p.returncode == 0 and "RUN=syn_opsd_hN " in p.stdout, p.stdout + p.stderr
                continue
            assert p.returncode == 2 and f"DISTILL_METHOD must be opsd, ead or eopd (got '{bad}')" in p.stderr, \
                p.stdout + p.stderr


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_run_recorded_with_other_settings_is_refused():
    """A RUN keeps its settings: a start whose settings differ from its pipeline_settings.txt exits 2."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        setf = os.path.join(td, "out", "syn_ead_hN", "pipeline_settings.txt")
        _write(setf, "distill_method=ead kl_tokens=512\n")
        p = _run(td, data, {"DISTILL_METHOD": "ead"})              # same settings: accepted
        assert p.returncode == 0, p.stdout + p.stderr
        p = _run(td, data, {"DISTILL_METHOD": "ead", "KL_TOKENS": "0"})
        assert p.returncode == 2 and "RUN syn_ead_hN was started with [distill_method=ead kl_tokens=512]" in p.stdout, \
            p.stdout + p.stderr
        p = _run(td, data, {"KL_TOKENS": "0"})                     # another method's RUN: not this record
        assert p.returncode == 0 and "RUN=syn_opsd_hN " in p.stdout, p.stdout + p.stderr


def test_selection_shared_by_methods_keeps_its_settings():
    """Two methods of one TAG share the selection: the second one must use the selection's KL_TOKENS."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        sel = os.path.join(data, "verl", "syn_hN")
        rec = os.path.join(sel, "selection_settings.txt")
        # the first method (opsd) built the selection with the defaults
        for f in ("rows.txt", "train.parquet"):
            _write(os.path.join(sel, f), "")
        _write(rec, "kl_tokens=512\n")
        _write(os.path.join(td, "out", "syn_opsd_hN", "pipeline_settings.txt"), "distill_method=opsd kl_tokens=512\n")
        for m in ("ead", "eopd"):
            p = _run(td, data, {"DISTILL_METHOD": m})                # same settings: only stage 4 is planned
            assert p.returncode == 0, p.stdout + p.stderr
            cmds = _cmds(p.stdout)
            assert len(cmds) == 1 and f"DISTILL_METHOD={m} RUN=syn_{m}_hN TRAIN_DATASET=syn_hN " in cmds[0], cmds
            for k in ("0", "all", "20"):                             # another KL_TOKENS: refused
                p = _run(td, data, {"DISTILL_METHOD": m, "KL_TOKENS": k})
                assert p.returncode == 2 and _cmds(p.stdout) == [], p.stdout + p.stderr
                assert (f"selection syn_hN (stages 1-3 of this TAG, shared by every DISTILL_METHOD) was started with "
                        "[kl_tokens=512]") in p.stdout, p.stdout
        # a selection still being built (record written, no rows.txt yet) is guarded the same way
        os.remove(os.path.join(sel, "rows.txt"))
        p = _run(td, data, {"DISTILL_METHOD": "ead", "KL_TOKENS": "0"})
        assert p.returncode == 2 and "was started with [kl_tokens=512]" in p.stdout, p.stdout + p.stderr
        p = _run(td, data, {"DISTILL_METHOD": "ead"})
        assert p.returncode == 0 and len(_cmds(p.stdout)) == 5, p.stdout + p.stderr
        # another TAG has its own selection and record
        selb = os.path.join(data, "verl", "syn_hN_b")
        for f in ("rows.txt", "train.parquet"):
            _write(os.path.join(selb, f), "")
        _write(os.path.join(selb, "selection_settings.txt"), "kl_tokens=512\n")
        p = _run(td, data, {"DISTILL_METHOD": "eopd", "TAG": "b"})
        assert p.returncode == 0 and "RUN=syn_eopd_hN_b TRAIN_DATASET=syn_hN_b " in p.stdout, p.stdout + p.stderr


def test_selection_without_record_is_checked_against_what_is_known():
    """A selection without selection_settings.txt (built outside the pipeline) is used as is, but checked against the
    pipeline_settings.txt of the other methods' RUNs of this TAG and against the kl_tokens of its scores."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        for f in ("rows.txt", "train.parquet"):
            _write(os.path.join(data, "verl", "syn_hN", f), "")
        p = _run(td, data, {"DISTILL_METHOD": "ead", "KL_TOKENS": "0"})   # nothing known: nothing to check
        assert p.returncode == 0 and "(not built by this pipeline): used as is" in p.stdout, p.stdout + p.stderr
        # an OPSD run of this TAG trained on it with kl_tokens=512: EAD with KL_TOKENS=0 is refused
        setf = os.path.join(td, "out", "syn_opsd_hN", "pipeline_settings.txt")
        _write(setf, "distill_method=opsd kl_tokens=512\n")
        p = _run(td, data, {"DISTILL_METHOD": "ead", "KL_TOKENS": "0"})
        assert p.returncode == 2 and _cmds(p.stdout) == [], p.stdout + p.stderr
        assert "selection syn_hN is used by RUN syn_opsd_hN with [kl_tokens=512]" in p.stdout, p.stdout
        p = _run(td, data, {"DISTILL_METHOD": "ead"})
        assert p.returncode == 0 and "RUN=syn_ead_hN " in p.stdout, p.stdout + p.stderr
        os.remove(setf)
        _write(os.path.join(td, "out", "filt", "score_kl_hN", "shard0.jsonl"),
               '{"row": 3, "kl": 0.01, "kl_tokens": 512, "n": 4}\n')
        p = _run(td, data, {"DISTILL_METHOD": "ead"})
        assert p.returncode == 0 and "used as is" in p.stdout, p.stdout + p.stderr
        for k in ("0", "all", "20"):
            p = _run(td, data, {"DISTILL_METHOD": "eopd", "KL_TOKENS": k})
            assert p.returncode == 2 and "selection syn_hN was picked from scores of kl_tokens=512" in p.stdout, \
                p.stdout + p.stderr


def test_selection_lock():
    """Not a dry run: with stages 1-3 still to run, a live owner of the selection lock (another method's pipeline of
    the same TAG) makes this pipeline exit 1 before any check that needs models or envs; its RUN lock is released.
    With the selection done no selection lock is taken (the run goes on to the setup checks: no model here, exit 2)."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = _data_dir(td)
        logs = os.path.join(td, "logs")
        lock = os.path.join(logs, "pipeline", ".selection_syn_hN.lock")
        host = subprocess.run(["hostname", "-s"], capture_output=True, text=True, check=True).stdout.strip()
        _write(os.path.join(lock, "owner"), f"{host} {os.getpid()}\n")
        env = dict(os.environ, DATA_DIR=data, OUT_DIR=os.path.join(td, "out"), CKPT_DIR=os.path.join(td, "ckpt"),
                   GEN_OUT=os.path.join(td, "gen_out"), LOG_DIR=logs, EMB_MODEL=os.path.join(td, "no_emb_model"),
                   BASE_MODEL=os.path.join(td, "no_base_model"), DISTILL_METHOD="ead")
        for k in ("TAG", "KL_TOKENS", "DRY_RUN"):
            env.pop(k, None)
        p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
        assert p.returncode == 1 and "another run_pipeline.sh builds the selection syn_hN" in p.stdout, \
            p.stdout + p.stderr
        assert os.path.isdir(lock) and not os.path.exists(os.path.join(logs, "pipeline", ".pipeline_syn_ead_hN.lock"))
        assert not os.path.exists(os.path.join(data, "verl", "syn_hN"))
        assert not os.path.exists(os.path.join(td, "out", "syn_ead_hN"))
        for f in ("rows.txt", "train.parquet"):
            _write(os.path.join(data, "verl", "syn_hN", f), "")
        p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "BASE_MODEL" in p.stdout and "builds the selection" not in p.stdout, \
            p.stdout + p.stderr
        assert os.path.isdir(lock)                                  # another owner's lock is left alone


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
