import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import psutil
import torch
from PIL import Image

from sentience_core.encoders import TriModalEncoders
from sentience_core.fusion_model import GatedTriModalFusion
from sentience_core.response_streamer import LocalResponseStreamer
from sentience_core.rl_policy import RLTonePolicy
from sentience_core.schemas import EmotionState, MELD_EMOTIONS

ROOT = Path(__file__).resolve().parent.parent
FUSION_CKPT = ROOT / "checkpoints" / "meld_fusion_head.pt"
RL_CKPT = ROOT / "checkpoints" / "rl_tone_policy.pt"


class SentiencePipeline:
    """End-to-end real-time Text + Audio + Vision affective ML pipeline."""

    def __init__(self) -> None:
        self.encoders = TriModalEncoders()
        self.device = self.encoders.device

        self.fusion = GatedTriModalFusion().to(self.device)
        if FUSION_CKPT.exists():
            self.fusion.load_state_dict(torch.load(FUSION_CKPT, map_location=self.device))
            print(f"[SentiencePipeline] Loaded MELD fusion checkpoint: {FUSION_CKPT.name}")
        self.fusion.eval()

        self.rl_policy = RLTonePolicy.load_or_init(RL_CKPT)
        print(f"[SentiencePipeline] Loaded RL tone policy: {RL_CKPT.name}")

        self.streamer = LocalResponseStreamer()
        self.hx: Optional[torch.Tensor] = None
        self.history: List[str] = []
        self.turn_id = 0

    def reset_dialogue(self) -> None:
        self.hx = None
        self.history.clear()
        self.turn_id = 0

    @torch.no_grad()
    def process_turn(
        self,
        text: str,
        audio: Optional[Union[str, np.ndarray]] = None,
        vision: Optional[Union[str, np.ndarray, Image.Image]] = None,
        speaker: str = "User",
    ) -> Tuple[EmotionState, Iterator[Tuple[str, float]]]:
        """Runs T+A+V encoding -> Fusion+GRU -> RL Policy -> returns (EmotionState, token_stream)."""
        t0 = time.time()
        self.turn_id += 1

        t_emb, a_emb, v_emb, mask = self.encoders.encode_turn(
            text=text, audio=audio, vision=vision
        )
        logits, weights, self.hx = self.fusion(
            t_emb.unsqueeze(0),
            a_emb.unsqueeze(0),
            v_emb.unsqueeze(0),
            mask.unsqueeze(0),
            self.hx,
        )

        probs = torch.softmax(logits.squeeze(0), dim=-1).cpu().tolist()
        mod_w = weights.squeeze(0).cpu().tolist()
        pred_idx = int(np.argmax(probs))
        emotion = MELD_EMOTIONS[pred_idx]
        confidence = float(probs[pred_idx])

        strategy, _ = self.rl_policy.select_strategy(probs, confidence, mod_w)
        state_ms = (time.time() - t0) * 1000.0

        state = EmotionState(
            turn_id=self.turn_id,
            emotion=emotion,
            confidence=round(confidence, 4),
            probabilities={e: round(p, 4) for e, p in zip(MELD_EMOTIONS, probs)},
            modality_weights={
                "text": round(mod_w[0], 4),
                "audio": round(mod_w[1], 4),
                "vision": round(mod_w[2], 4),
            },
            strategy=strategy,
            state_latency_ms=round(state_ms, 1),
        )

        self.history.append(f"{speaker}: {text}")
        token_stream = self.streamer.stream_response(text, state, self.history)
        return state, token_stream

    @staticmethod
    def resource_snapshot() -> dict:
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_mb": round(psutil.virtual_memory().used / (1024 * 1024), 1),
        }