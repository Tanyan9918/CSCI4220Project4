# Fine-tuning GPT-2 Mini (CPU only)

## Setup (Python 3.10+, internet needed for the first run)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run (put your CSV in this folder as data.csv)
    python finetune.py data.csv --max-rows 200 --epochs 1    # quick test
    python finetune.py data.csv                              # real run, 2 epochs
    python compare.py --prompts "An opening like your data" "Another one"
    python app.py

If the wrong CSV column is picked, add `--text-column NAME`.

## Model
`erwanf/gpt2-mini` (about 39M parameters, MIT licence), downloaded automatically.
For DistilGPT-2 instead: `python finetune.py data.csv --base distilgpt2`

## Deployment
`app.py` is the command-line interface. It prints peak RAM so you can confirm
the under-1 GB target.

## Comparing with Part 1
Fill in the Part 1 column and samples in `comparison.md`. Loss values are only
directly comparable if Part 1 used the same tokenizer and validation rows;
otherwise say so in your report.

Then discuss text quality, coherence and loss, based on what you actually see.
Rerunning compare.py overwrites comparison.md, so fill it in last.
