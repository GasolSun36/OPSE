"""Stage 2: from the trained generator to a veRL training parquet of (problem, hint) rows.

  harvest        sample the step-30 generator, keep samples that pass the reward's gates (one shard per GPU)
  build_bank     dedup the harvest shards on the problem (embedding cosine >= 0.95, then token Jaccard > 0.7)
  simple_filter  Ask-to-Distill's format gate + quality filter (vendored in ask2distill/, Apache-2.0)
  build_parquet  bank -> $DATA_DIR/verl/syn_*/train.parquet (the hint is the teacher's reference block)

Driven by scripts/stage2_harvest.sh and scripts/stage2_bank.sh.
"""
