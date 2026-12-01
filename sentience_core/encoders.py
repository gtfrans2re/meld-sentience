from typing import Optional, Tuple, Union
import cv2
import librosa
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
)

TEXT_MODEL_ID = "distilroberta-base"
AUDIO_MODEL_ID = "facebook/wav2vec2-base"
VISION_MODEL_ID = "trpakov/vit-face-expression"


class TriModalEncoders:
    """Local frozen feature extractors for Text, Audio, and Vision (768-d each)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[TriModalEncoders] Loading encoders on {self.device}...")

        # 1. Text Encoder (82.1M)
        self.text_tok = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
        self.text_model = AutoModel.from_pretrained(TEXT_MODEL_ID).to(self.device).eval()

        # 2. Audio Encoder (94.4M)
        self.audio_proc = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL_ID)
        self.audio_model = Wav2Vec2Model.from_pretrained(AUDIO_MODEL_ID).to(self.device).eval()

        # 3. Vision Encoder (85.8M)
        self.vision_proc = AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
        self.vision_model = AutoModel.from_pretrained(VISION_MODEL_ID).to(self.device).eval()

        self.embed_dim = 768

    def parameter_counts(self) -> dict:
        return {
            "text_encoder": sum(p.numel() for p in self.text_model.parameters()),
            "audio_encoder": sum(p.numel() for p in self.audio_model.parameters()),
            "vision_encoder": sum(p.numel() for p in self.vision_model.parameters()),
        }

    @torch.no_grad()
    def encode_text(self, text: Optional[str]) -> Tuple[torch.Tensor, float]:
        if not text or not text.strip():
            return torch.zeros(self.embed_dim, device=self.device), 0.0
        inputs = self.text_tok(
            text.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)
        out = self.text_model(**inputs).last_hidden_state
        # Mean pool over tokens
        emb = out.mean(dim=1).squeeze(0)
        return emb, 1.0

    @torch.no_grad()
    def encode_audio(
        self, audio_input: Optional[Union[str, np.ndarray]], sr: int = 16000
    ) -> Tuple[torch.Tensor, float]:
        if audio_input is None:
            return torch.zeros(self.embed_dim, device=self.device), 0.0
        try:
            if isinstance(audio_input, str):
                wav, _ = librosa.load(audio_input, sr=sr, mono=True, duration=6.0)
            else:
                wav = np.asarray(audio_input, dtype=np.float32)
            if wav.size < 400:
                return torch.zeros(self.embed_dim, device=self.device), 0.0

            inputs = self.audio_proc(
                wav, sampling_rate=sr, return_tensors="pt", padding=True
            ).to(self.device)
            out = self.audio_model(**inputs).last_hidden_state
            emb = out.mean(dim=1).squeeze(0)
            return emb, 1.0
        except Exception as exc:
            print(f"[TriModalEncoders] Audio encode skipped: {exc}")
            return torch.zeros(self.embed_dim, device=self.device), 0.0

    @torch.no_grad()
    def encode_vision(
        self, vision_input: Optional[Union[str, np.ndarray, Image.Image]]
    ) -> Tuple[torch.Tensor, float]:
        if vision_input is None:
            return torch.zeros(self.embed_dim, device=self.device), 0.0
        try:
            if isinstance(vision_input, str):
                img = Image.open(vision_input).convert("RGB")
            elif isinstance(vision_input, np.ndarray):
                rgb = cv2.cvtColor(vision_input, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
            else:
                img = vision_input.convert("RGB")

            inputs = self.vision_proc(images=img, return_tensors="pt").to(self.device)
            out = self.vision_model(**inputs).last_hidden_state
            emb = out[:, 0, :].squeeze(0)  # CLS token
            return emb, 1.0
        except Exception as exc:
            print(f"[TriModalEncoders] Vision encode skipped: {exc}")
            return torch.zeros(self.embed_dim, device=self.device), 0.0

    def encode_turn(
        self,
        text: Optional[str] = None,
        audio: Optional[Union[str, np.ndarray]] = None,
        vision: Optional[Union[str, np.ndarray, Image.Image]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_emb, t_m = self.encode_text(text)
        a_emb, a_m = self.encode_audio(audio)
        v_emb, v_m = self.encode_vision(vision)
        mask = torch.tensor([t_m, a_m, v_m], dtype=torch.float32, device=self.device)
        return t_emb, a_emb, v_emb, mask