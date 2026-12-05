"""Write comparison.md: the fine-tuned model, with room for the Part 1 model."""
import argparse
import json
import math
import os
import sys

import torch

import common

p = argparse.ArgumentParser()
p.add_argument("--prompts", nargs="+",
               default=["The most important thing is", "In the beginning,", "I think that"],
               help="Use openings that resemble your dataset")
p.add_argument("--part1-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "part1"),
               help="Folder holding the Part 1 files (GenerateChat.py, transformer.pth, vocabulary.json)")
args = p.parse_args()

with open(f"{common.FINETUNED_DIR}/metrics.json") as f:
    m = json.load(f)
model, tok = common.load_model()
part1 = None
model_file = os.path.join(args.part1_dir, "transformer.pth")
vocab_file = os.path.join(args.part1_dir, "vocabulary.json")
if os.path.exists(model_file) and os.path.exists(vocab_file):
    sys.path.insert(0, args.part1_dir)  # Part 1 files import each other by plain name
    from GenerateChat import GenerateChat
    part1 = GenerateChat(model_file, vocab_file)
    part1_params = sum(p.numel() for p in part1.transformer.parameters())
else:
    print(f"Part 1 files not found in {args.part1_dir}; leaving that column blank.")
after = m["history"][-1]["val_loss"]

lines = [
    "# Model comparison", "",
    "| Metric | Part 1 model | Fine-tuned |", "|---|---|---|",
    f"| Parameters | {f'{part1_params / 1e6:.1f}M' if part1 else ''} | {m['parameters'] / 1e6:.1f}M |",
    f"| Validation loss | n/a | {after:.3f} |",
    f"| Perplexity | n/a | {math.exp(after):.1f} |",
    "", "_Loss and perplexity are not comparable across the two models: they use different tokenizers and vocabularies._",
    "", "## Samples",
]
for prompt in args.prompts:
    lines += ["", f"### Prompt: {prompt}"]
    torch.manual_seed(0)
    text = common.generate(model, tok, prompt).replace("\n", " ")
    lines += ["", f"**Fine-tuned:** {text}"]
    if part1:
        p1_text = part1.generate_response(prompt).replace("\n", " ")
        lines += ["", f"**Part 1 model:** {p1_text}"]
    else:
        lines += ["", "**Part 1 model:** "]

with open("comparison.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
