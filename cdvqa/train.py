import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .model import LightweightCDVQA
from .dataset import CDVQADataset, CDVQATokenizer, CDVQAAnswerVocab, collate_fn
from .evaluate import evaluate_model
import json

def train(
    data_dir: str = "data/raw/cdvqa",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    synthetic: bool = False,
    checkpoint_dir: str = "models/checkpoints",
    seed: int = 42
):
    # Set deterministic seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}", flush=True)

    # Build tokenizers/vocab
    tokenizer = CDVQATokenizer()
    ans_vocab = CDVQAAnswerVocab()

    if synthetic:
        # Build synthetic vocab
        tokenizer.build_vocab(["what changed?", "describe the change", "count the buildings"])
        ans_vocab.build_vocab(["urban expansion", "no change", "2 buildings"])
    else:
        # Load training split to build vocab deterministically
        try:
            train_path = os.path.join(data_dir, "train.json")
            if not os.path.exists(train_path):
                raise FileNotFoundError(f"DATASET_NOT_AVAILABLE: {train_path}")
            with open(train_path, 'r') as f:
                train_data = json.load(f)
            tokenizer.build_vocab([item['question'] for item in train_data])
            ans_vocab.build_vocab([item['answer'] for item in train_data if 'answer' in item])
        except FileNotFoundError as e:
            print(e, flush=True)
            return

    print(f"Vocabulary Size: Questions={tokenizer.vocab_size}, Answers={ans_vocab.vocab_size}", flush=True)

    train_dataset = CDVQADataset(data_dir, "train", tokenizer, ans_vocab, is_train=True, synthetic=synthetic)
    val_dataset = CDVQADataset(data_dir, "val", tokenizer, ans_vocab, is_train=False, synthetic=synthetic)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = LightweightCDVQA(vocab_size=tokenizer.vocab_size, hidden_dim=512)
    model.classifier[-1] = nn.Linear(512, ans_vocab.vocab_size) # Adjust output dim to actual answer vocab
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "cdvqa_resnet18_best.pt")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_idx, (t1, t2, questions, lengths, answers, _) in enumerate(train_loader):
            t1, t2 = t1.to(device), t2.to(device)
            questions, answers = questions.to(device), answers.to(device)

            optimizer.zero_grad()
            logits = model(t1, t2, questions, lengths)
            loss = criterion(logits, answers)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx + 1}/{len(train_loader)} - Loss: {loss.item():.4f}", flush=True)

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        val_metrics = evaluate_model(model, val_loader, device)
        val_acc = val_metrics["overall_accuracy"]
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}", flush=True)

        if val_acc >= best_acc:
            best_acc = val_acc
            print(f"New best validation accuracy ({best_acc:.4f}). Saving checkpoint...", flush=True)
            
            # Save checkpoint containing enough information for reproducible inference & provenance
            checkpoint = {
                "model_name": "LightweightCDVQA_ResNet18",
                "model_version": "1.0.0",
                "dataset_name": "EuroSAT_Sentinel2_CDVQA" if not synthetic else "synthetic_cdvqa",
                "dataset_split": "train/val",
                "training_status": "completed",
                "real_dataset_trained": not synthetic,
                "adaptation_status": "remote_sensing_finetuned" if not synthetic else "synthetic_validation",
                "epochs": epochs,
                "seed": seed,
                "metrics": val_metrics,
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "validation_accuracy": best_acc,
                "vocab": {
                    "tokenizer": tokenizer.word2idx,
                    "ans_vocab": ans_vocab.ans2idx
                },
                "config": {
                    "embed_dim": 256,
                    "hidden_dim": 512,
                    "vocab_size": tokenizer.vocab_size,
                    "ans_vocab_size": ans_vocab.vocab_size
                }
            }
            torch.save(checkpoint, best_model_path)

    print("Training complete.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw/cdvqa")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--synthetic", action="store_true", help="Run with synthetic data")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        synthetic=args.synthetic
    )
