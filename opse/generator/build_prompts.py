"""Build the generator's train file GENRL_HINT_NOANS.parquet (veRL RL-dataset format) from qh_format.

N_ROWS identical rows [system: qh_format.SYS_HINT_NOANS, user: qh_format.USER_HINT] (qh_format.generator_messages;
the hint must not reveal the final answer). The RL trainer reads them in order (data.shuffle=False, 8 rows per step),
so the row count only bounds the number of steps.

  python -m opse.generator.build_prompts [--out_dir DIR]
Default --out_dir: $DATA_DIR/prompts (DATA_DIR from env.sh). scripts/stage1_generator_rl.sh runs it (generator env)
when the train file is missing.
"""
import argparse
import os

import pandas as pd

from opse.common import qh_format as QH

N_ROWS = 4096


def build(n=N_ROWS):
    """The train file as a DataFrame; row i has extra_info.index 'genrl_<i>'."""
    msgs = QH.generator_messages()
    return pd.DataFrame([{"data_source": "genrl", "prompt": msgs, "ability": "MATH",
                          "reward_model": {"ground_truth": "N/A", "style": "rule-lighteval/MATH_v2"},
                          "extra_info": {"index": f"genrl_{i}"}} for i in range(n)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", default=os.path.join(os.environ.get("DATA_DIR", "data"), "prompts"))
    a = ap.parse_args(argv)
    out = build()
    dst = os.path.join(a.out_dir, QH.PROMPT_FILE + ".parquet")
    os.makedirs(a.out_dir, exist_ok=True)
    out.to_parquet(dst + ".tmp")          # then rename: an interrupted build leaves no partial train file behind
    os.replace(dst + ".tmp", dst)
    print(len(out), "rows ->", dst)
    print(out["prompt"][0][0]["content"][:400])
    return dst


if __name__ == "__main__":
    main()
