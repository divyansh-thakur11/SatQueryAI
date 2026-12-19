import torch
import torch.nn as nn
import torchvision.models as models

class LightweightCDVQA(nn.Module):
    """
    Lightweight CDVQA Model based on Phase 3E specification.
    Takes T1, T2 images and a Question, produces an answer classification.
    """
    def __init__(self, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        # 1. Shared Visual Encoder (ResNet18)
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Remove the final fully connected layer to get feature maps
        self.visual_encoder = nn.Sequential(*list(resnet.children())[:-1])
        # ResNet18 output is 512-dimensional
        self.visual_proj = nn.Linear(512, hidden_dim)

        # 2. Text Encoder
        # Simple GRU-based text encoder
        self.word_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.text_encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)

        # 3. Multimodal Fusion & Classification Head
        # We concatenate: T1, T2, T2-T1, abs(T2-T1), and Question Text
        # T1, T2, diff, abs_diff -> 4 vectors of size hidden_dim
        # Question text -> 1 vector of size hidden_dim
        # Total concatenated size = 5 * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(5 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, t1: torch.Tensor, t2: torch.Tensor, questions: torch.Tensor, lengths: torch.Tensor):
        """
        Args:
            t1: (B, 3, H, W)
            t2: (B, 3, H, W)
            questions: (B, max_seq_len) token indices
            lengths: (B,) lengths of each sequence
        Returns:
            logits: (B, vocab_size)
        """
        # Encode Images
        # Visual encoder returns (B, 512, 1, 1), squeeze to (B, 512)
        v1 = self.visual_encoder(t1).view(t1.size(0), -1)
        v2 = self.visual_encoder(t2).view(t2.size(0), -1)
        
        # Project to hidden_dim
        v1 = self.visual_proj(v1)
        v2 = self.visual_proj(v2)

        # Compute difference and absolute difference
        diff = v2 - v1
        abs_diff = torch.abs(diff)

        # Encode Text
        embedded = self.word_embeddings(questions)
        # Pack sequence to handle variable lengths
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, q_hidden = self.text_encoder(packed)
        # q_hidden is (1, B, hidden_dim) for a 1-layer GRU
        q_hidden = q_hidden.squeeze(0)

        # Multimodal Fusion
        fused = torch.cat([v1, v2, diff, abs_diff, q_hidden], dim=1)

        # Classification
        logits = self.classifier(fused)
        return logits
