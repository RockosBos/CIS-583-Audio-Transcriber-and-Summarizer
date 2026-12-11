import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import config
import random
import re

device = "cuda"
tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(config.BASE_MODEL).to(device)

ds = load_dataset("abisee/cnn_dailymail", "3.0.0")
train_data = ds["train"].select(range(config.TRAIN_SAMPLES))

FILLER_WORDS = ["um", "uh", "um,", "uh,", "you know,", "like,", "I mean,", "so,", "well,"]

def add_disfluencies(text, p=0.07):
    out = []
    for w in text.split():
        r = random.random()
        if r < p:
            out.append(random.choice(FILLER_WORDS))       # filler
        elif r < p + 0.02:
            out.append(w)                                 # stutter / repeat
        elif r < p + 0.035 and len(w) > 3:
            out.append(w[: len(w) // 2] + "-")            # false start
        out.append(w)
    text = " ".join(out)
    if random.random() < 0.5:                             # transcripts often lack punctuation/case
        text = re.sub(r"[.,!?;:]", "", text).lower()
    return text

BULLET = "<extra_id_0>"

def collate(batch):
    src = []
    for b in batch:
        article = b["article"]
        if random.random() < 0.7:
            article = add_disfluencies(article)
        src.append("list key points, if possible provide a point for every two hundred characters in the input text: " + article)
    tgt = [BULLET + " " + f" {BULLET} ".join(b["highlights"].split("\n")) for b in batch]
    x = tok(src, max_length=config.MAX_IN, truncation=True, padding=True, return_tensors="pt")
    y = tok(tgt, max_length=config.MAX_OUT, truncation=True, padding=True, return_tensors="pt")
    labels = y.input_ids.masked_fill(y.input_ids == tok.pad_token_id, -100)
    return {"input_ids": x.input_ids, "attention_mask": x.attention_mask, "labels": labels}

loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=0.01)
use_bf16 = torch.cuda.is_bf16_supported()

model.train()
for epoch in range(config.EPOCHS):
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        if step % 100 == 0:
            print(f"epoch {epoch} step {step} loss {loss.item():.4f}")

config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(config.MODEL_DIR)
tok.save_pretrained(config.MODEL_DIR)
print("Saved to", config.MODEL_DIR)