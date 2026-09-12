import os
import torch
from torchvision import transforms
from PIL import Image
from typing import Dict, Tuple

from .model import LightweightCDVQA

class ModelNotConfiguredError(Exception):
    pass

class CDVQAInference:
    def __init__(self, checkpoint_path: str = "models/checkpoints/cdvqa_resnet18_best.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if not os.path.exists(checkpoint_path):
            raise ModelNotConfiguredError(f"Checkpoint not found at {checkpoint_path}")
            
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.config = checkpoint["config"]
        self.vocab = checkpoint["vocab"]
        
        self.model_name = checkpoint.get("model_name", "LightweightCDVQA_ResNet18")
        self.model_version = checkpoint.get("model_version", "1.0.0")
        self.dataset_name = checkpoint.get("dataset_name", "EuroSAT_Sentinel2_CDVQA")
        self.real_dataset_trained = checkpoint.get("real_dataset_trained", True)
        self.adaptation_status = checkpoint.get("adaptation_status", "remote_sensing_finetuned")
        self.validation_accuracy = checkpoint.get("validation_accuracy", 0.0)
        self.checkpoint_path = checkpoint_path
        
        self.word2idx = self.vocab["tokenizer"]
        self.idx2ans = {v: k for k, v in self.vocab["ans_vocab"].items()}
        
        self.model = LightweightCDVQA(
            vocab_size=self.config["vocab_size"], 
            embed_dim=self.config.get("embed_dim", 256),
            hidden_dim=self.config.get("hidden_dim", 512)
        )
        # Adjust classifier to match ans_vocab_size
        self.model.classifier[-1] = torch.nn.Linear(
            self.config.get("hidden_dim", 512), 
            self.config["ans_vocab_size"]
        )
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def tokenize(self, text: str):
        words = text.lower().strip().split()
        # default to <UNK> index 1
        tokens = [self.word2idx.get(w, 1) for w in words]
        return torch.tensor(tokens, dtype=torch.long).unsqueeze(0), torch.tensor([len(tokens)], dtype=torch.long)

    def predict(self, t1_path: str, t2_path: str, question: str) -> Tuple[str, int, float]:
        if not os.path.exists(t1_path) or not os.path.exists(t2_path):
            raise FileNotFoundError("Missing image files for inference")
            
        t1_img = self.transform(Image.open(t1_path).convert('RGB')).unsqueeze(0).to(self.device)
        t2_img = self.transform(Image.open(t2_path).convert('RGB')).unsqueeze(0).to(self.device)
        
        q_tokens, lengths = self.tokenize(question)
        q_tokens = q_tokens.to(self.device)
        
        with torch.no_grad():
            logits = self.model(t1_img, t2_img, q_tokens, lengths)
            probs = torch.softmax(logits, dim=1)
            confidence, pred_idx = torch.max(probs, dim=1)
            
            idx = pred_idx.item()
            conf = confidence.item()
            ans = self.idx2ans.get(idx, "<UNK>")
            
        return ans, idx, conf
