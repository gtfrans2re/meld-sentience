from pathlib import Path
from typing import List, Optional, Tuple
import torch
import torch.nn as nn

STRATEGIES: List[str] = [
    "warm_empathetic",
    "calm_deescalate",
    "playful_celebrate",
    "curious_follow_up",
    "concise_neutral",
]


class RLTonePolicy(nn.Module):
    """Lightweight REINFORCE policy mapping [7 emo probs, confidence, 3 mod weights] -> 5 strategies."""

    def __init__(self, state_dim: int = 11, hidden_dim: int = 64, num_actions: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

    @torch.no_grad()
    def select_strategy(
        self,
        probs: List[float],
        confidence: float,
        mod_weights: List[float],
    ) -> Tuple[str, float]:
        x = torch.tensor(probs + [confidence] + mod_weights, dtype=torch.float32).unsqueeze(0)
        logits = self.forward(x)
        action_probs = torch.softmax(logits, dim=-1).squeeze(0)
        idx = int(action_probs.argmax().item())
        return STRATEGIES[idx], float(action_probs[idx].item())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def load_or_init(cls, ckpt_path: Optional[Path] = None) -> "RLTonePolicy":
        model = cls()
        if ckpt_path and ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        return model