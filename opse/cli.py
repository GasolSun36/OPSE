"""The ``opse`` command: one subcommand per stage of the OPSE recipe.

Every subcommand runs the repository's script for that stage (``scripts/...``). Its flags become the environment
variables the script reads (``opse distill --method ead`` = ``DISTILL_METHOD=ead bash scripts/stage4_distill.sh``),
``--env KEY=VALUE`` passes any other variable, and positional arguments go to the script unchanged. ``--dry-run``
prints the resolved settings and the commands of the stage and runs nothing. The stage scripts source ``env.sh``
themselves (paths, the two environments; README, Installation); the Python tools (``table``, ``data``,
``contamination``) are run after sourcing ``env.sh``, in the distillation environment (``DISTILL_ACTIVATE``; if it
cannot be activated, in the interpreter that runs ``opse``). The command itself only needs Python 3.

    opse --help                        the subcommands
    opse <subcommand> --help           its flags, and the script it runs
    opse run --dry-run                 the whole recipe, planned but not run

The scripts and configs are read from the repository checkout (``pip install -e .``, or ``python -m opse`` from the
repository root); a non-editable install is not supported.
"""
import argparse
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# How the Python tools run: env.sh first (paths set in env.local.sh, e.g. OUT_DIR), then the distillation env, as the
# stage scripts do. $0 = the interpreter running opse (the fallback), $1 = the repository root, then the arguments.
PY_WRAPPER = ('source "$1/env.sh" || exit 2; shift; '
              'if eval "$DISTILL_ACTIVATE" >/dev/null 2>&1; then py=python; '
              'else echo "opse: could not activate the distillation env (DISTILL_ACTIVATE=$DISTILL_ACTIVATE);'
              ' running with $0" >&2; py="$0"; fi; exec "$py" "$@"')


def _choices(*c):
    return {"choices": c}


# subcommand -> (help, runner, script relative to ROOT, supports DRY_RUN, positional usage or None,
#                [(flag, ENV, help, extra argparse kwargs)])
# runner: "bash" = bash <script>, "python" = <this python> <script>, "module" = <this python> -m <script>
SUBCOMMANDS = {
    "run": ("the whole recipe on one 8-GPU machine, stages 1-4 (and 5 with --eval local); resumable",
            "bash", "scripts/run_pipeline.sh", True, None, [
                ("--method", "DISTILL_METHOD", "stage-4 loss: opsd (default, the paper's), ead or eopd",
                 _choices("opsd", "ead", "eopd")),
                ("--tag", "TAG", "suffix of every name, for a second independent run", {}),
                ("--eval", "EVAL", "none (default) | local: after training, evaluate the base model, AMC23 on "
                 "EVAL_STEPS and the test sets on the step with the highest AMC23",
                 _choices("none", "local")),
                ("--eval-steps", "EVAL_STEPS", "steps evaluated on AMC23 with --eval local (default: 10 20 .. 200)",
                 {}),
                ("--kl-tokens", "KL_TOKENS", "selection prefix length L (default 512; 0 or all = full responses)", {}),
                ("--gpus", "GPUS", "GPU ids for stages 2a, 3 and 5 (default: all)", {}),
            ]),
    "synth": ("stage 1: train the synthesizer with GRPO against the frozen model (30 steps)",
              "bash", "scripts/stage1_generator_rl.sh", True, "[EXP]", [
                  ("--print-config", "PRINT_CONFIG", "print the trainer's resolved Hydra config (CPU) and exit",
                   {"action": "store_const", "const": "1"}),
              ]),
    "merge-synth": ("convert a synthesizer checkpoint to Hugging Face format (stage 2a does it when needed)",
                    "bash", "scripts/merge_generator.sh", False, "[EXP] [STEP]", []),
    "harvest": ("stage 2a: sample (problem, hint) pairs from the trained synthesizer, one shard per GPU",
                "bash", "scripts/stage2_harvest.sh", True, None, [
                    ("--exp", "GEN_EXP", "synthesizer experiment (default e2hN_i4)", {}),
                    ("--step", "STEP", "synthesizer checkpoint (default 30)", {}),
                    ("--n", "N", "samples per shard (default 6000)", {}),
                    ("--shards", "SHARDS", "shard indices (default 0 1 2 3 4 5 6 7)", {}),
                    ("--gpus", "GPUS", "GPU ids, one shard per GPU at a time", {}),
                    ("--model", "MODEL", "harvest this Hugging Face model dir instead", {}),
                ]),
    "bank": ("stage 2b: deduplicate and filter the harvest into the problem bank and its veRL parquet",
             "bash", "scripts/stage2_bank.sh", True, None, [
                 ("--exp", "GEN_EXP", "synthesizer experiment (default e2hN_i4)", {}),
                 ("--step", "STEP", "harvested checkpoint (default 30)", {}),
                 ("--bank", "BANK", "bank name (default hN30_i4)", {}),
                 ("--ds", "DS", "bank parquet name (default syn_hN_i4)", {}),
             ]),
    "select": ("stage 3: score every bank pair by the teacher-student KL on short prefixes, keep the N lowest",
               "bash", "scripts/stage3_select.sh", True, None, [
                   ("--data", "DATA", "bank parquet (default $DATA_DIR/verl/syn_hN_i4/train.parquet)", {}),
                   ("--tag", "TAG", "score tag (default hN)", {}),
                   ("--kl-dir", "KL_DIR", "score dir (default $OUT_DIR/filt/score_kl_<tag>)", {}),
                   ("--kl-tokens", "KL_TOKENS", "prefix length L (default 512; 0 or all = full responses)", {}),
                   ("--name", "NAME", "training set name (default syn_hN)", {}),
                   ("--stages", "STAGES", "kl and/or pick (default: both)", {}),
                   ("--gpus", "GPUS", "GPU ids (default: all)", {}),
               ]),
    "distill": ("stage 4: on-policy self-distillation on the selected pairs (200 steps, 8 GPUs)",
                "bash", "scripts/stage4_distill.sh", True, "[HYDRA_OVERRIDE ...]", [
                    ("--method", "DISTILL_METHOD", "loss: opsd (default, the paper's), ead or eopd",
                     _choices("opsd", "ead", "eopd")),
                    ("--run", "RUN", "run name (default syn_<method>_hN)", {}),
                    ("--train-dataset", "TRAIN_DATASET", "training set name (default syn_hN)", {}),
                    ("--steps", "TOTAL_STEPS", "optimizer steps (default 200, a multiple of 5)", {}),
                    ("--eval", "EVAL", "none (default) | local: after training, AMC23 on the merged steps, then the "
                     "test sets on the one with the highest AMC23 (no base model)",
                     _choices("none", "local")),
                ]),
    "eval": ("stage 5: the paper's evaluation (3 seeds x 16 samples, 38,912 tokens): AMC23 on every step of a run, "
             "then AIME24/AIME25/HMMT25 on the step with the highest AMC23; all four for the base model or a model dir",
             "bash", "scripts/stage5_eval.sh", True, "RUN [STEP ...] | base | NAME [STEP] (with --model)", [
                 ("--model", "EVAL_MODEL", "evaluate this Hugging Face model dir as NAME:STEP", {}),
                 ("--steps", "STEPS", "steps of RUN to evaluate on AMC23 (default 10 20 .. 200)", {}),
                 ("--scope", "EVAL_SCOPE", "select (default: AMC23 on every step, then the test sets on the selected "
                  "step) | all (the four benchmarks on every step)", _choices("select", "all")),
                 ("--gpus", "GPUS", "GPU ids, one cell per GPU at a time", {}),
                 ("--follow", "FOLLOW", "keep waiting for checkpoints while training runs",
                  {"action": "store_const", "const": "1"}),
             ]),
    "table": ("results table: every evaluated step against the base model, and the selected (highest-AMC23) step",
              "module", "opse.eval.table", False, "[TAG ...] [--base ...] [--tsv OUT]", []),
    "data": ("download and verify the four evaluation benchmarks into $DATA_DIR/verl",
             "python", "scripts/setup/download_eval_data.py", False, "[--verify] [--out DIR] [--force] ...", []),
    "models": ("download the base model and the embedding model at their pinned revisions",
               "bash", "scripts/setup/download_models.sh", False, None, []),
    "setup-gen-env": ("create the synthesizer environment (conda; stages 1-2)",
                      "bash", "scripts/setup/setup_gen_env.sh", False, None, []),
    "setup-distill-env": ("create the distillation environment (venv overlay; stages 2b-5)",
                          "bash", "scripts/setup/setup_distill_env.sh", False, None, []),
    "contamination": ("n-gram overlap of selected training sets with the evaluation benchmarks",
                      "python", "scripts/contamination_check.py", False, "--out DIR --synth NAME=PATH ...", []),
}


def _own_flags(name):
    """{flag: takes a value} of a subcommand (its stage flags plus --env, --dry-run, -h/--help)."""
    own = {"--env": True, "--dry-run": False, "-h": False, "--help": False}
    for flag, _, _, kw in SUBCOMMANDS[name][5]:
        own[flag] = kw.get("action") != "store_const"
    return own


def parser():
    ap = argparse.ArgumentParser(prog="opse", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", metavar="<subcommand>", required=True)
    for name, (hlp, runner, script, dry, pos, flags) in SUBCOMMANDS.items():
        target = f"python -m {script}" if runner == "module" else script
        p = sub.add_parser(name, help=hlp, formatter_class=argparse.RawDescriptionHelpFormatter,
                           usage=f"opse {name} [flags] {pos or ''}".rstrip(),
                           description=f"{hlp}\n\nruns: {target}" + (
                               f"\nother arguments ({pos}) go to it unchanged, in order" if pos else ""))
        for flag, env, fhelp, kw in flags:
            extra = {} if kw.get("action") == "store_const" else {"metavar": env}
            p.add_argument(flag, dest=f"env_{env}", help=f"{fhelp} [{env}]", **extra, **kw)
        p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                       help="any other environment variable of the script (repeatable)")
        p.add_argument("--dry-run", action="store_true",
                       help="print what would run, run nothing" + (" [DRY_RUN=1]" if dry else ""))
    return ap


def split_args(argv):
    """(the opse part of argv, the arguments for the script). After the subcommand, a token is opse's when it is one
    of the subcommand's flags (with its value); everything else, and everything after "--", goes to the script in
    its original order."""
    if not argv or argv[0].startswith("-") or argv[0] not in SUBCOMMANDS:
        return argv, []
    own, mine, rest = _own_flags(argv[0]), [argv[0]], []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            rest += argv[i + 1:]
            break
        flag = tok.split("=", 1)[0]
        if flag in own:
            mine.append(tok)
            if own[flag] and "=" not in tok and i + 1 < len(argv):
                mine.append(argv[i + 1])
                i += 1
        else:
            rest.append(tok)
        i += 1
    return mine, rest


def build(argv):
    """(subcommand, environment overrides, command, print only) for an opse command line."""
    mine, extra = split_args(list(argv))
    a = parser().parse_args(mine)
    hlp, runner, script, dry, pos, flags = SUBCOMMANDS[a.cmd]
    if extra and not pos:
        raise SystemExit(f"opse {a.cmd}: unexpected arguments {extra} (see opse {a.cmd} --help)")
    env = {}
    for kv in a.env:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            raise SystemExit(f"opse: --env takes KEY=VALUE, got {kv!r}")
        env[k] = v
    for _, var, _, _ in flags:
        v = getattr(a, f"env_{var}")
        if v is not None:
            env[var] = str(v)
    if a.dry_run and dry:
        env["DRY_RUN"] = "1"
    if runner == "bash":
        cmd = ["bash", os.path.join(ROOT, script)] + extra
    else:
        py_args = ([os.path.join(ROOT, script)] if runner == "python" else ["-m", script]) + extra
        cmd = ["bash", "-c", PY_WRAPPER, sys.executable, ROOT] + py_args
    return a.cmd, env, cmd, a.dry_run and not dry


def shown(env, cmd):
    """The command line as printed: the Python tools as `python ARGS` in the distillation env after env.sh."""
    if cmd[:3] == ["bash", "-c", PY_WRAPPER]:
        cmd = ["(source env.sh; $DISTILL_ACTIVATE)", "python"] + cmd[5:]
        return " ".join([f"{k}={shlex.quote(v)}" for k, v in env.items()] + cmd[:1] + [shlex.quote(c) for c in cmd[1:]])
    return " ".join([f"{k}={shlex.quote(v)}" for k, v in env.items()] + [shlex.quote(c) for c in cmd])


def main(argv=None):
    name, env, cmd, print_only = build(sys.argv[1:] if argv is None else argv)
    if print_only:
        print(f"+ {shown(env, cmd)}")
        return 0
    if not os.path.isdir(os.path.join(ROOT, "scripts")):
        raise SystemExit(f"opse: no scripts/ next to the package ({ROOT}); use a checkout of the repository")
    full = {**os.environ, **env}
    full["PYTHONPATH"] = ROOT + (os.pathsep + full["PYTHONPATH"] if full.get("PYTHONPATH") else "")
    print(f"+ {shown(env, cmd)}", file=sys.stderr, flush=True)
    # replace this process: the script gets Ctrl-C itself (its traps clean up) and its exit status is ours
    os.execvpe(cmd[0], cmd, full)


if __name__ == "__main__":
    sys.exit(main())
