import time
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

MELD_EMOTIONS: List[str] = [
    "neutral",
    "joy",
    "surprise",
    "anger",
    "sadness",
    "disgust",
    "fear",
]

MeldEmotion = Literal[
    "neutral",
    "joy",
    "surprise",
    "anger",
    "sadness",
    "disgust",
    "fear",
]

ResponseStrategy = Literal[
    "warm_empathetic",
    "calm_deescalate",
    "playful_celebrate",
    "curious_follow_up",
    "concise_neutral",
]


class MultimodalTurn(BaseModel):
    turn_id: int
    speaker: str = "user"
    text: str
    audio_path: Optional[str] = None
    video_frame_path: Optional[str] = None
    timestamp: float = Field(default_factory=time.time)


class EmotionState(BaseModel):
    turn_id: int
    emotion: MeldEmotion
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    modality_weights: Dict[str, float]  # Gated attention weights for text, audio, vision
    strategy: ResponseStrategy
    state_latency_ms: float
    timestamp: float = Field(default_factory=time.time)