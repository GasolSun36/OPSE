"""Generator RL (stage 1): GRPO of Qwen3-4B-Instruct-2507 writing <problem>/<hint>, rewarded by the opsdcons reward.

  main            entry point (veRL GRPO trainer with the reward worker swapped in)
  reward_worker   veRL reward worker: answer sampling (vLLM), gates, A2D teacher forcing, diversity / novelty
  opsdcons        the reward's pure decision / combination logic (testable without a GPU)
  solver_engine   the vLLM sampler of the reward worker
  rule_reward     the null rule-based reward veRL requires
  build_prompts   the generator's train file (data/prompts/GENRL_HINT_NOANS.parquet)
"""
