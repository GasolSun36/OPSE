"""Selection (stage 3): score every bank row with the base model, keep the 1600 rows with the smallest KL.

  score_kl   GPU pass: 4 student samples per row, each generated for only K = 512 tokens by default (0 = full
             responses), teacher-forced under the student and the hinted-teacher prompt -> mean per-token
             teacher-student KL per row (shard jsonl)
  pick       CPU: rows with a finite KL -> the 1600 smallest -> $DATA_DIR/verl/<name>/{train.parquet,rows.txt}
  common     prompts, sampling parameters, seeds and vLLM engine arguments of the GPU pass

Driver: scripts/stage3_select.sh.
"""
