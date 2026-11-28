# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `distillation env missing or broken` | `DISTILL_ACTIVATE` does not activate a working env: run `scripts/setup/setup_distill_env.sh` or set it in `env.local.sh` |
| `missing eval set(s) ...` / `eval sets missing (...)` (exit 2) | the four benchmarks are not in `$DATA_DIR/verl`: run `python scripts/setup/download_eval_data.py` (with the same `DATA_DIR`) |
| `download_eval_data.py` reports `NOT VERIFIED` | with `--verify`: a file in `$DATA_DIR/verl` was changed or is missing; rerun without `--verify` to rebuild it. Otherwise a downloaded source file differs from the pinned revision and nothing was written: check `HF_ENDPOINT`, the Hugging Face cache, or the files given with `--rlcsd-file` / `--hmmt-file` |
| `generator env missing or broken` | the same for `GEN_ACTIVATE` and `scripts/setup/setup_gen_env.sh` (checked only while stages 1-2 still have to run) |
| `ImportError: opse` inside Ray workers | `PYTHONPATH` was set after `ray start`. The scripts export it first; a stale Ray head from another shell can still hold the old one: `ray stop --force` |
| `CUDA error: invalid argument` in the stage-4 weight sync | vLLM sleep mode was enabled; keep `enable_sleep_mode: false` |
| flashinfer / deepspeed JIT fails to link `-lcudart` | conda's CUDA has no `lib64`. The stage scripts set `LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib`; do the same by hand |
| generator rollout assertion in `CuMemAllocator` | do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` for stage 1 (the reward worker sets it for itself) |
| `merge_generator.sh` killed | the merge needs more than 24 GB of CPU memory; run it on a GPU node, not on a small CPU job |
| `run_pipeline.sh` exits 2 with `RUN ... was started with [...]` | this run name was first started with other settings (`$OUT_DIR/<run>/pipeline_settings.txt`); use those settings, or another `TAG` |
| `run_pipeline.sh` exits 2 with `selection ... was started with [...]`, `is used by RUN` or `was picked from scores of kl_tokens` | the selection of this `TAG` (shared by the three methods) was built with another `KL_TOKENS`; use that one, or another `TAG` |
| `run_pipeline.sh` exits 1 with `another run_pipeline.sh builds the selection` | another method's pipeline of the same `TAG` is running stages 1-3; rerun once its stage 3 is done |
| `stage4_distill.sh` exits 2 with `RUN ... was started with DISTILL_METHOD=...` | the run dir belongs to another method (`$OUT_DIR/<run>/distill_method`); use that method to resume it, or another `RUN` |
| `DISTILL_METHOD must be opsd, ead or eopd` | the stage-4 method is one of these three lower-case names (unset = `opsd`) |
| a stage says `another ... holds <lock>` | another live process runs this name. A lock whose process died on the same host is taken over automatically; a lock written on another host is not: if that run is gone, remove the lock dir named in the message by hand |
| a stage-3 shard fails with `holds rows scored with kl_tokens`, or the pick with `holds scores of kl_tokens` | the score dir holds scores of another `KL_TOKENS`; use another `TAG` or `KL_DIR` (or the `KL_TOKENS` it was scored with) |
| two stage-4 runs on one machine fail to start Ray | their default Ray ports clash; give one of them another `DISTILL_RAY_PORT` |
