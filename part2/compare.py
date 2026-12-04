"""Write comparison.md: the fine-tuned model, with room for the Part 1 model."""
import argparse
import json
import math
import os

import torch

import common

p = argparse.ArgumentParser()
p.add_argument("--prompts", nargs="+",
               default=["The most important thing is", "In the beginning,", "I think that"],
               help="Use openings that resemble your dataset")
p.add_argument("--part1", default=".git", help="Path to the Part 1 model")
args = p.parse_args()

with open(f"{common.FINETUNED_DIR}/metrics.json") as f:
    m = json.load(f)
model, tok = common.load_model()
part1 = common.load_model(args.part1) if os.path.exists(args.part1) else None
after = m["history"][-1]["val_loss"]

lines = [
    "# Model comparison", "",
    "| Metric | Part 1 model | Fine-tuned |", "|---------------------|",
    f"| Parameters | | {m['parameters'] / 1e6:.1f}M |",
    f"| Validation loss | | {after:.3f} |",
    f"| Perplexity | | {math.exp(after):.1f} |",
    "", "## Samples",
]
for prompt in args.prompts:
    lines += ["", f"### Prompt: {prompt}"]
    torch.manual_seed(0)
    text = common.generate(model, tok, prompt).replace("\n", " ")
    lines += ["", f"**Fine-tuned:** {text}"]
    if part1:
        torch.manual_seed(0)
        p1_text = common.generate(*part1, prompt).replace("\n", " ")
        lines += ["", f"**Part 1 model:** {p1_text}"]
    else:
        lines += ["", "**Part 1 model:** "]

with open("comparison.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
