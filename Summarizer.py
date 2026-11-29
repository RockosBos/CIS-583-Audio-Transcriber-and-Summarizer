import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.utils.data import DataLoader

MAX_IN, MAX_OUT = 512, 128

def collate(batch):
    src = ["summarize: " + b["article"] for b in batch]
    tgt = [b["highlights"] for b in batch]
    x = tok(src, max_length=MAX_IN, truncation=True, padding=True, return_tensors="pt")
    y = tok(tgt, max_length=MAX_OUT, truncation=True, padding=True, return_tensors="pt")
    labels = y.input_ids.masked_fill(y.input_ids == tok.pad_token_id, -100)
    return {"input_ids": x.input_ids, "attention_mask": x.attention_mask, "labels": labels}

device = "cuda"
model_name = "t5-base"   # change per Step 3
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

ds = load_dataset("cnn_dailymail", "3.0.0")
train_data = ds["train"].select(range(10000))
val_data = ds["validation"].select(range(500))

train_loader = DataLoader(train_data, batch_size=4, shuffle=True, collate_fn=collate)
val_loader = DataLoader(val_data, batch_size=8, collate_fn=collate)

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
EPOCHS = 3
use_bf16 = torch.cuda.is_bf16_supported()

for epoch in range(EPOCHS):
    model.train()
    for step, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        if step % 100 == 0:
            print(f"epoch {epoch} step {step} loss {loss.item():.4f}")

    # validation loss
    model.eval()
    total, n = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                total += model(**batch).loss.item()
            n += 1
    print(f"epoch {epoch} val loss {total/n:.4f}")

model.save_pretrained("t5-summarizer")
tok.save_pretrained("t5-summarizer")