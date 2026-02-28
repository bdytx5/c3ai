"""
Context Cascade Compression — GPT-2 Edition
Train a GPT-2 encoder/decoder pair to compress long context into N latent tokens.
Loss: KL distillation (student w/ latent tokens must match teacher w/ full context).
Auto-pushes to HuggingFace every SAVE_EVERY_N epochs if loss improves.

Usage:
    python train_gpt2.py
"""

import os, tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Model, GPT2LMHeadModel, GPT2Tokenizer
from huggingface_hub import HfApi, login
from datasets import load_dataset
from tqdm.auto import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
HF_REPO_ID      = "youngbrett48/c3-gpt2"
HF_TOKEN        = os.environ.get("HF_TOKEN", "")  # set via: export HF_TOKEN=hf_...
HF_DATASET      = "Elriggs/openwebtext-100k"

LATENT_TOKENS   = 32
MAX_CONTEXT_LEN = 512
MAX_INPUT_LEN   = 256
BATCH_SIZE      = 4
GRAD_ACCUM      = 4
LR              = 1e-4
NUM_EPOCHS      = 20
SAVE_EVERY_N    = 2
KL_TEMP         = 2.0

# ── Model ─────────────────────────────────────────────────────────────────────
class C3GPT2(nn.Module):
    def __init__(self, latent_len=32):
        super().__init__()
        self.latent_len = latent_len

        self.encoder     = GPT2Model.from_pretrained("gpt2")
        self.decoder     = GPT2LMHeadModel.from_pretrained("gpt2")
        self.latent_slots = nn.Embedding(latent_len, self.encoder.config.n_embd)
        self.projector   = nn.Linear(self.encoder.config.n_embd, self.decoder.config.n_embd)

    def encode_context(self, context_ids, context_mask):
        ctx_embeds = self.encoder.wte(context_ids)
        B = ctx_embeds.size(0)
        slots      = self.latent_slots.weight.unsqueeze(0).expand(B, -1, -1)
        combined   = torch.cat([ctx_embeds, slots], dim=1)
        slot_mask  = torch.ones(B, self.latent_len, device=context_ids.device)
        full_mask  = torch.cat([context_mask, slot_mask], dim=1)
        out        = self.encoder(inputs_embeds=combined, attention_mask=full_mask)
        return self.projector(out.last_hidden_state[:, -self.latent_len:, :])

    def forward_student(self, context_ids, context_mask, input_ids, input_mask):
        latent        = self.encode_context(context_ids, context_mask)
        prompt_embeds = self.decoder.transformer.wte(input_ids)
        combined      = torch.cat([latent, prompt_embeds], dim=1)
        lat_mask      = torch.ones(input_ids.size(0), self.latent_len, device=input_ids.device)
        full_mask     = torch.cat([lat_mask, input_mask], dim=1)
        out           = self.decoder(inputs_embeds=combined, attention_mask=full_mask)
        return out.logits[:, self.latent_len:, :]

    def forward_teacher(self, context_ids, context_mask, input_ids, input_mask):
        ctx_embeds = self.decoder.transformer.wte(context_ids)
        inp_embeds = self.decoder.transformer.wte(input_ids)
        combined   = torch.cat([ctx_embeds, inp_embeds], dim=1)
        full_mask  = torch.cat([context_mask, input_mask], dim=1)
        out        = self.decoder(inputs_embeds=combined, attention_mask=full_mask)
        return out.logits[:, -input_ids.size(1):, :]


# ── Loss ──────────────────────────────────────────────────────────────────────
def distillation_loss(student_logits, teacher_logits, labels, temp=2.0, alpha=0.5):
    _, _, V = student_logits.shape
    s_log = F.log_softmax(student_logits / temp, dim=-1).view(-1, V)
    t_prob = F.softmax(teacher_logits / temp, dim=-1).view(-1, V)
    kl = F.kl_div(s_log, t_prob, reduction="batchmean") * (temp ** 2)
    shift_logits = student_logits[:, :-1, :].contiguous().view(-1, V)
    shift_labels = labels[:, 1:].contiguous().view(-1)
    ce = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    return alpha * kl + (1 - alpha) * ce, kl.item(), ce.item()


# ── Dataset ───────────────────────────────────────────────────────────────────
class C3Dataset(Dataset):
    """
    Splits each openwebtext document into two halves:
      context = first half  (what the encoder compresses)
      input   = second half (what the decoder must predict)
    """
    def __init__(self, hf_dataset_name, tokenizer, max_ctx=512, max_inp=256):
        self.data    = load_dataset(hf_dataset_name, split="train")
        self.tok     = tokenizer
        self.max_ctx = max_ctx
        self.max_inp = max_inp

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]["text"]
        mid  = len(text) // 2
        context = text[:mid]
        inp_text = text[mid:]

        ctx_enc = self.tok(context,  max_length=self.max_ctx, truncation=True,
                           padding="max_length", return_tensors="pt")
        inp_enc = self.tok(inp_text, max_length=self.max_inp, truncation=True,
                           padding="max_length", return_tensors="pt")

        input_ids = inp_enc.input_ids[0]
        labels    = input_ids.clone()
        labels[labels == self.tok.pad_token_id] = -100

        return {
            "context_ids":  ctx_enc.input_ids[0],
            "context_mask": ctx_enc.attention_mask[0],
            "input_ids":    input_ids,
            "input_mask":   inp_enc.attention_mask[0],
            "labels":       labels,
        }


# ── HF Push ───────────────────────────────────────────────────────────────────
def push_to_hf(model, tokenizer, repo_id, epoch, loss):
    api = HfApi()
    with tempfile.TemporaryDirectory() as tmpdir:
        model.decoder.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)
        torch.save({
            "encoder":      model.encoder.state_dict(),
            "projector":    model.projector.state_dict(),
            "latent_slots": model.latent_slots.state_dict(),
            "latent_len":   model.latent_len,
            "epoch":        epoch,
            "loss":         loss,
        }, os.path.join(tmpdir, "c3_encoder.pt"))
        api.upload_folder(
            folder_path=tmpdir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"epoch {epoch} | loss {loss:.4f}",
        )
    print(f"  Pushed to HF: {repo_id} (epoch {epoch}, loss {loss:.4f})")


# ── Device setup (TPU > CUDA > CPU) ───────────────────────────────────────────
try:
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
    USE_TPU = True
    print("TPU detected")
except ImportError:
    USE_TPU = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")


def step_optimizer(scaler, optimizer, model):
    if USE_TPU:
        xm.optimizer_step(optimizer)
        optimizer.zero_grad()
    else:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    login(token=HF_TOKEN)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model     = C3GPT2(latent_len=LATENT_TOKENS).to(device)
    dataset   = C3Dataset(HF_DATASET, tokenizer, MAX_CONTEXT_LEN, MAX_INPUT_LEN)

    if USE_TPU:
        import torch_xla.distributed.parallel_loader as pl
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        loader = pl.MpDeviceLoader(loader, device)
    else:
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler    = torch.cuda.amp.GradScaler(enabled=not USE_TPU)

    print(f"Dataset: {len(dataset)} samples")
    print(f"Params:  {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    best_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = total_kl = total_ce = 0.0
        optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}")
        for step, batch in enumerate(pbar):
            context_ids  = batch["context_ids"].to(device)
            context_mask = batch["context_mask"].to(device)
            input_ids    = batch["input_ids"].to(device)
            input_mask   = batch["input_mask"].to(device)
            labels       = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=not USE_TPU):
                student_logits = model.forward_student(context_ids, context_mask, input_ids, input_mask)
                with torch.no_grad():
                    teacher_logits = model.forward_teacher(context_ids, context_mask, input_ids, input_mask)
                loss, kl, ce = distillation_loss(student_logits, teacher_logits, labels, temp=KL_TEMP)
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward() if not USE_TPU else loss.backward()

            if (step + 1) % GRAD_ACCUM == 0:
                step_optimizer(scaler, optimizer, model)

            total_loss += loss.item() * GRAD_ACCUM
            total_kl   += kl
            total_ce   += ce
            pbar.set_postfix(loss=f"{loss.item()*GRAD_ACCUM:.4f}", kl=f"{kl:.4f}", ce=f"{ce:.4f}")

        if USE_TPU:
            xm.mark_step()

        avg_loss = total_loss / len(dataset) * BATCH_SIZE
        avg_kl   = total_kl   / len(dataset) * BATCH_SIZE
        avg_ce   = total_ce   / len(dataset) * BATCH_SIZE
        print(f"\nEpoch {epoch} | loss={avg_loss:.4f}  kl={avg_kl:.4f}  ce={avg_ce:.4f}")

        if epoch % SAVE_EVERY_N == 0 and avg_loss < best_loss:
            best_loss = avg_loss
            push_to_hf(model, tokenizer, HF_REPO_ID, epoch, avg_loss)

    print(f"\nDone. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
