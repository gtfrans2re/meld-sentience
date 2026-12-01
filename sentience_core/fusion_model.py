from typing import Optional, Tuple
import torch
import torch.nn as nn


class GatedTriModalFusion(nn.Module):
    """
    Gated Cross-Modal Fusion + Temporal GRU for 7-class MELD emotion recognition.
    Total parameters: ~1.2M.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 7,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Modality-specific projections
        self.text_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vision_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learned gating network over concatenated projected modalities
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )

        # Temporal conversational context across turns
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        t_emb: torch.Tensor,
        a_emb: torch.Tensor,
        v_emb: torch.Tensor,
        mask: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            t_emb, a_emb, v_emb: (B, T, 768) or (B, 768)
            mask: (B, T, 3) or (B, 3) with 1.0 for available modalities, 0.0 for missing
            hx: optional GRU hidden state (1, B, hidden_dim)
        Returns:
            logits: (B, T, 7) or (B, 7)
            weights: (B, T, 3) or (B, 3) normalized modality gating weights
            next_hx: (1, B, hidden_dim)
        """
        squeeze_time = False
        if t_emb.dim() == 2:
            t_emb = t_emb.unsqueeze(1)
            a_emb = a_emb.unsqueeze(1)
            v_emb = v_emb.unsqueeze(1)
            mask = mask.unsqueeze(1)
            squeeze_time = True

        ht = self.text_proj(t_emb)
        ha = self.audio_proj(a_emb)
        hv = self.vision_proj(v_emb)

        concat = torch.cat([ht, ha, hv], dim=-1)  # (B, T, 3*H)
        gate_logits = self.gate_net(concat)       # (B, T, 3)

        # Mask out unavailable modalities before softmax
        gate_logits = gate_logits.masked_fill(mask <= 0.0, -1e9)
        weights = torch.softmax(gate_logits, dim=-1)  # (B, T, 3)

        # Weighted sum of modality representations
        stacked = torch.stack([ht, ha, hv], dim=-2)   # (B, T, 3, H)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=-2)  # (B, T, H)

        seq_out, next_hx = self.temporal_gru(fused, hx)
        logits = self.classifier(seq_out)

        if squeeze_time:
            logits = logits.squeeze(1)
            weights = weights.squeeze(1)

        return logits, weights, next_hx

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())