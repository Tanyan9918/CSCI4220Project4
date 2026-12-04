"""Command-line demo (CPU only). Type a prompt, get a 2-3 sentence continuation."""
import common

model, tokenizer = common.load_model()
print("Type a prompt (blank line to quit).")
while True:
    try:
        prompt = input("\nPrompt> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not prompt:
        break
    print(f"\n{prompt} {common.generate(model, tokenizer, prompt)}")
    print(f"\n(peak RAM so far: {common.peak_ram_mb():.0f} MB)")
