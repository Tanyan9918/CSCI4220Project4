"""Loading, training, evaluation and generation shared by all scripts."""
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import count_sentences, first_sentences

BASE_MODEL = "erwanf/gpt2-mini"
FINETUNED_DIR = "outputs/finetuned"
BLOCK_SIZE = 128  # training/evaluation window


# model helpers 
def logits_of(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def load_model(source=FINETUNED_DIR):
    """Load a fine-tuned folder or a Hugging Face model. Returns (model, tokenizer)."""
    if source == FINETUNED_DIR and not os.path.isdir(source):
        raise SystemExit(f"{source} not found. Run finetune.py first.")
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source)
    return model.eval(), tokenizer


# training and evaluation 
def make_blocks(texts, tokenizer):
    """Join all rows (separated by end-of-text) and cut into fixed windows."""
    ids = []
    for text in texts:
        ids += tokenizer.encode(text) + [tokenizer.eos_token_id]
    size = BLOCK_SIZE + 1
    blocks = [ids[i:i + size] for i in range(0, len(ids), size)]
    # The last window may be short: pad it, and ignore the padding in the loss.
    last = blocks[-1]
    pad = size - len(last)
    blocks[-1] = last + [-100] * pad
    return torch.tensor(blocks)


def batch_loss(model, batch, reduction="mean"):
    inputs, targets = batch[:, :-1], batch[:, 1:]
    inputs = inputs.masked_fill(inputs == -100, 0)
    logits = logits_of(model, inputs)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           ignore_index=-100, reduction=reduction)


@torch.no_grad()
def evaluate(model, blocks, batch_size=8):
    """Average loss per token on the validation windows."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i:i + batch_size]
        total += batch_loss(model, batch, reduction="sum").item()
        count += (batch[:, 1:] != -100).sum().item()
    return total / count


def train(model, train_blocks, val_blocks, epochs, lr, batch_size=8):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(train_blocks) / batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    history = [{"epoch": 0, "val_loss": evaluate(model, val_blocks)}]
    print(f"Before training: val loss {history[0]['val_loss']:.3f}")
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_blocks))
        total, n = 0.0, 0
        for i in range(0, len(order), batch_size):
            loss = batch_loss(model, train_blocks[order[i:i + batch_size]])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total, n = total + loss.item(), n + 1
            if n % 20 == 0:
                print(f"  epoch {epoch} step {n}: loss {total / n:.3f}")
        val = evaluate(model, val_blocks)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val})
        print(f"Epoch {epoch}: train loss {total / n:.3f}, val loss {val:.3f}")
    model.eval()
    return history, time.time() - start


def save_metrics(folder, model, history, seconds, base):
    with open(f"{folder}/metrics.json", "w") as f:
        json.dump({"base": base, "parameters": sum(p.numel() for p in model.parameters()),
                   "train_seconds": round(seconds), "history": history}, f, indent=2)


# generation
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=90, temperature=0.8, top_k=40,
             repetition_penalty=1.2):
    """Return a continuation of up to 3 sentences."""
    ids = tokenizer.encode(prompt)
    if not ids:
        return ""
    window = model.config.n_positions - 1
    new = []
    for _ in range(max_new_tokens):
        x = torch.tensor([(ids + new)[-window:]])
        logits = logits_of(model, x)[0, -1].clone()
        for t in set((ids + new)[-64:]):
            logits[t] = logits[t] / repetition_penalty if logits[t] > 0 else logits[t] * repetition_penalty
        if not new:
            logits[tokenizer.eos_token_id] = float("-inf")  # never return nothing
        values, indices = torch.topk(logits / temperature, top_k)
        token = indices[torch.multinomial(F.softmax(values, dim=-1), 1)].item()
        if token == tokenizer.eos_token_id:
            break
        new.append(token)
        if count_sentences(tokenizer.decode(new)) >= 3:
            break
    return first_sentences(tokenizer.decode(new), 3)


def peak_ram_mb():
    """Peak memory used by this process."""
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
    except ImportError:  # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024 ** 2
