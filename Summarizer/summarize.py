import argparse, sys, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import config
from utils import chunk_text, clean_transcript

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(config.MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_DIR).to(device).eval()

BULLET = "<extra_id_0>"

def summarize_chunk(text):
    x = tok("list key points, if possible provide a point for every two hundred characters in the input text: " + text, max_length=config.MAX_IN, truncation=True,
            return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**x, max_length=config.MAX_OUT, num_beams=4,
                             no_repeat_ngram_size=3, early_stopping=True)
    raw = tok.decode(out[0], skip_special_tokens=False)
    raw = raw.replace("<pad>", "").replace("</s>", "")
    return [p.strip() for p in raw.split(BULLET) if p.strip()]

def summarize(text):
    text = clean_transcript(text)
    seen, bullets = set(), []
    for chunk in chunk_text(text, tok):
        for b in summarize_chunk(chunk):
            if b.lower() not in seen:
                seen.add(b.lower())
                bullets.append(b)
    return "\n".join(f"- {b}" for b in bullets)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="?", help="path to a .txt file (omit to process data/input/)")
    p.add_argument("-o", "--output", help="output file path")
    args = p.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.input:
        files = [Path(args.input)]
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
        print(summarize(text))
        return
    else:
        files = sorted(config.INPUT_DIR.glob("*.txt"))

    for f in files:
        text = f.read_text(encoding="utf-8")
        summary = summarize(text)
        out = Path(args.output) if args.output and len(files) == 1 \
            else config.OUTPUT_DIR / f"{f.stem}_summary.txt"
        out.write_text(summary, encoding="utf-8")
        print(f"{f.name} -> {out}")

if __name__ == "__main__":
    main()