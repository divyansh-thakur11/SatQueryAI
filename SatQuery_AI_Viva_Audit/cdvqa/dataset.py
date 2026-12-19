import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from typing import List, Dict, Tuple, Optional

class CDVQATokenizer:
    def __init__(self):
        # 0: PAD, 1: UNK
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def build_vocab(self, texts: List[str]):
        """Constructs vocabulary. MUST be called only on training data."""
        for text in texts:
            words = text.lower().strip().split()
            for w in words:
                if w not in self.word2idx:
                    self.word2idx[w] = self.vocab_size
                    self.idx2word[self.vocab_size] = w
                    self.vocab_size += 1

    def encode(self, text: str) -> List[int]:
        return [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in text.lower().strip().split()]

class CDVQAAnswerVocab:
    def __init__(self):
        self.ans2idx = {}
        self.idx2ans = {}
        self.vocab_size = 0

    def build_vocab(self, answers: List[str]):
        """Constructs answer vocabulary. MUST be called only on training data."""
        for ans in answers:
            ans = str(ans).strip().lower()
            if ans not in self.ans2idx:
                self.ans2idx[ans] = self.vocab_size
                self.idx2ans[self.vocab_size] = ans
                self.vocab_size += 1

    def encode(self, ans: str) -> int:
        return self.ans2idx.get(str(ans).strip().lower(), -1)

class CDVQADataset(Dataset):
    def __init__(
        self, 
        data_path: str, 
        split: str, 
        tokenizer: CDVQATokenizer, 
        ans_vocab: CDVQAAnswerVocab,
        image_size: Tuple[int, int] = (256, 256),
        is_train: bool = False,
        synthetic: bool = False,
        num_synthetic_samples: int = 100
    ):
        self.data_path = data_path
        self.split = split
        self.tokenizer = tokenizer
        self.ans_vocab = ans_vocab
        self.image_size = image_size
        self.is_train = is_train
        self.synthetic = synthetic
        self.num_synthetic_samples = num_synthetic_samples
        
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.samples = []
        if self.synthetic:
            self._generate_synthetic_data()
        else:
            self._load_real_data()

    def _generate_synthetic_data(self):
        for i in range(self.num_synthetic_samples):
            self.samples.append({
                "t1_path": f"synthetic_t1_{i}.jpg",
                "t2_path": f"synthetic_t2_{i}.jpg",
                "question": "what changed?",
                "answer": "urban expansion",
                "q_type": "change_description"
            })
            
    def _load_real_data(self):
        # Check if dataset path exists
        split_file = os.path.join(self.data_path, f"{self.split}.json")
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"DATASET_NOT_AVAILABLE: {split_file} not found.")
            
        manifest_file = os.path.join(self.data_path, "manifest.json")
        if os.path.exists(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as mf:
                    manifest_data = json.load(mf)
                if "EuroSAT" in manifest_data.get("dataset_name", ""):
                    raise FileNotFoundError(f"DATASET_NOT_AVAILABLE: {self.data_path} contains synthetic EuroSAT pairs, not authentic Yuan-CDVQA imagery.")
            except FileNotFoundError:
                raise
            except Exception:
                pass

        with open(split_file, 'r') as f:
            self.samples = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        if self.synthetic:
            # Generate random noise images for synthetic testing
            t1_img = torch.rand(3, self.image_size[0], self.image_size[1])
            t2_img = torch.rand(3, self.image_size[0], self.image_size[1])
        else:
            t1_path = sample['t1_path']
            t2_path = sample['t2_path']
            if not os.path.exists(t1_path):
                t1_path = os.path.join(self.data_path, sample['t1_path'])
            if not os.path.exists(t2_path):
                t2_path = os.path.join(self.data_path, sample['t2_path'])
            if not os.path.exists(t1_path) or not os.path.exists(t2_path):
                raise FileNotFoundError(f"Missing image files: {t1_path} or {t2_path}")
            
            t1_img = self.transform(Image.open(t1_path).convert('RGB'))
            t2_img = self.transform(Image.open(t2_path).convert('RGB'))

        q_tokens = self.tokenizer.encode(sample['question'])
        q_len = len(q_tokens)
        
        # answer might be empty during test, handle appropriately
        ans_idx = -1
        if 'answer' in sample:
            ans_idx = self.ans_vocab.encode(sample['answer'])

        return {
            't1': t1_img,
            't2': t2_img,
            'question': torch.tensor(q_tokens, dtype=torch.long),
            'length': torch.tensor(q_len, dtype=torch.long),
            'answer': torch.tensor(ans_idx, dtype=torch.long),
            'q_type': sample.get('q_type', 'unknown')
        }

def collate_fn(batch):
    # Sort batch by sequence length descending for pack_padded_sequence
    batch.sort(key=lambda x: x['length'], reverse=True)
    
    t1 = torch.stack([x['t1'] for x in batch])
    t2 = torch.stack([x['t2'] for x in batch])
    
    # Pad questions
    lengths = torch.stack([x['length'] for x in batch])
    max_len = lengths.max().item()
    
    questions = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, x in enumerate(batch):
        questions[i, :x['length']] = x['question']
        
    answers = torch.stack([x['answer'] for x in batch])
    q_types = [x['q_type'] for x in batch]
    
    return t1, t2, questions, lengths, answers, q_types
