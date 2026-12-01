import argparse
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from sentience_core.encoders import TEXT_MODEL_ID
from sentience_core.fusion_model import GatedTriModalFusion
from sentience_core.schemas import MELD_EMOTIONS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "meld"
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

MELD_URLS = {
    "train": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
    "dev": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
    "test": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
}
EMO2IDX = {e: i for i, e in enumerate(MELD_EMOTIONS)}


def download_meld_csvs() -> Dict[str, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, url in MELD_URLS.items():
        dst = DATA_DIR / f"{split}_sent_emo.csv"
        if not dst.exists():
            print(f"[MELD] Downloading {split} split...")
            urllib.request.urlretrieve(url, dst)
        paths[split] = dst
    return paths


@torch.no_grad()
def extract_dialogue_features(
    csv_path: Path,
    tok: AutoTokenizer,
    text_model: AutoModel,
    device: str,
    max_dialogues: int = 0,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Groups MELD utterances by Dialogue_ID and extracts batched DistilRoBERTa embeddings."""
    df = pd.read_csv(csv_path)
    df = df[df["Emotion"].str.lower().isin(EMO2IDX)].copy()
    df["label"] = df["Emotion"].str.lower().map(EMO2IDX)

    dialogues = []
    grouped = list(df.groupby("Dialogue_ID", sort=False))
    if max_dialogues > 0:
        grouped = grouped[:max_dialogues]

    for _, grp in tqdm(grouped, desc=f"Encoding {csv_path.stem}"):
        grp = grp.sort_values("Utterance_ID")
        texts = grp["Utterance"].astype(str).tolist()
        labels = torch.tensor(grp["label"].tolist(), dtype=torch.long)

        inputs = tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        ).to(device)
        out = text_model(**inputs).last_hidden_state
        # Attention-masked mean pooling
        attn = inputs["attention_mask"].unsqueeze(-1).float()
        embs = ((out * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1.0)).cpu()
        dialogues.append((embs, labels))

    return dialogues


def evaluate(model: GatedTriModalFusion, dialogues: List[Tuple[torch.Tensor, torch.Tensor]], device: str):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for t_seq, labels in dialogues:
            t_seq = t_seq.unsqueeze(0).to(device)  # (1, T, 768)
            zeros = torch.zeros_like(t_seq)
            mask = torch.zeros((1, t_seq.size(1), 3), device=device)
            mask[:, :, 0] = 1.0  # Text stream active
            logits, _, _ = model(t_seq, zeros, zeros, mask)
            preds = logits.squeeze(0).argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    w_f1 = f1_score(y_true, y_pred, average="weighted")
    m_f1 = f1_score(y_true, y_pred, average="macro")
    return w_f1, m_f1, y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-dialogues", type=int, default=0, help="0 = full MELD split")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TrainMELD] Running on {device}")

    paths = download_meld_csvs()
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
    text_model = AutoModel.from_pretrained(TEXT_MODEL_ID).to(device).eval()

    train_dlgs = extract_dialogue_features(paths["train"], tok, text_model, device, args.max_dialogues)
    dev_dlgs = extract_dialogue_features(paths["dev"], tok, text_model, device, max(0, args.max_dialogues // 4))
    test_dlgs = extract_dialogue_features(paths["test"], tok, text_model, device, max(0, args.max_dialogues // 2))

    # Class weights to counter MELD's heavy neutral class imbalance
    all_labels = np.concatenate([lbl.numpy() for _, lbl in train_dlgs])
    counts = np.bincount(all_labels, minlength=len(MELD_EMOTIONS)).astype(np.float32)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)

    model = GatedTriModalFusion().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(weight=weights)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    best_dev_wf1 = 0.0
    ckpt_path = CKPT_DIR / "meld_fusion_head.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(train_dlgs)
        total_loss = 0.0

        for t_seq, labels in train_dlgs:
            t_seq = t_seq.unsqueeze(0).to(device)
            labels = labels.to(device)
            zeros = torch.zeros_like(t_seq)
            mask = torch.zeros((1, t_seq.size(1), 3), device=device)
            mask[:, :, 0] = 1.0

            optimizer.zero_grad()
            logits, _, _ = model(t_seq, zeros, zeros, mask)
            loss = criterion(logits.squeeze(0), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        dev_wf1, dev_mf1, _, _ = evaluate(model, dev_dlgs, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {total_loss/len(train_dlgs):.4f} | Dev W-F1: {dev_wf1:.4f} | Dev Macro-F1: {dev_mf1:.4f}")

        if dev_wf1 > best_dev_wf1:
            best_dev_wf1 = dev_wf1
            torch.save(model.state_dict(), ckpt_path)

    # Final evaluation on MELD test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_wf1, test_mf1, y_true, y_pred = evaluate(model, test_dlgs, device)
    report = classification_report(y_true, y_pred, target_names=MELD_EMOTIONS, digits=4, zero_division=0)
    print("\n=== MELD Test Set Results ===")
    print(report)
    print(f"Test Weighted-F1: {test_wf1:.4f} | Test Macro-F1: {test_mf1:.4f}")

    metrics = {
        "device": device,
        "epochs": args.epochs,
        "train_dialogues": len(train_dlgs),
        "test_dialogues": len(test_dlgs),
        "best_dev_weighted_f1": round(best_dev_wf1, 4),
        "test_weighted_f1": round(test_wf1, 4),
        "test_macro_f1": round(test_mf1, 4),
        "fusion_params": model.parameter_count(),
    }
    with open(LOG_DIR / "meld_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved metrics    -> {LOG_DIR / 'meld_eval_metrics.json'}")


if __name__ == "__main__":
    main()