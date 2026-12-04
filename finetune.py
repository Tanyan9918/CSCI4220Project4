"""Fine-tune a small pre-trained model on your CSV."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common
from data import load_texts

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--text-column")
p.add_argument("--max-rows", type=int)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--base", default=common.BASE_MODEL,
               help="Hugging Face name or local folder with real weights")
args = p.parse_args()

torch.manual_seed(42)
train_texts, val_texts = load_texts(args.csv, args.text_column, max_rows=args.max_rows)
tokenizer = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForCausalLM.from_pretrained(args.base)
history, seconds = common.train(model, common.make_blocks(train_texts, tokenizer),
                                common.make_blocks(val_texts, tokenizer), args.epochs, args.lr)
model.save_pretrained(common.FINETUNED_DIR)
tokenizer.save_pretrained(common.FINETUNED_DIR)
common.save_metrics(common.FINETUNED_DIR, model, history, seconds, args.base)
print(f"Saved to {common.FINETUNED_DIR}")
