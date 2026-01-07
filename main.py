from __future__ import annotations

import argparse
from src.orchestrator import Orchestrator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file", default=None)
    args = ap.parse_args()

    orch = Orchestrator(
        train_pairs_path_for_baseline="data/train.txt",
        checkpoint_path="checkpoints/model.pt",
        vocab_path="checkpoints/vocab.json",
    )

    if args.input_file:
        res = orch.run_file(args.input_file)
        for r in res:
            print("=" * 80)
            print(f"[{r.idx}] INPUT: {r.original}")
            print("RULE:", r.baseline_text)
            print("LSTM:", r.lstm_text)
    else:
        print("Gợi ý: chạy GUI bằng: python -m src.ui_tk")


if __name__ == "__main__":
    main()
