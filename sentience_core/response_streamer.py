import json
import os
import time
from typing import Iterator, List, Tuple
import requests

from sentience_core.schemas import EmotionState

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")

STRATEGY_INSTRUCTIONS = {
    "warm_empathetic": "Respond with warmth, validation, and gentle empathy.",
    "calm_deescalate": "Respond calmly, neutrally, and help lower tension without being defensive.",
    "playful_celebrate": "Respond with upbeat, celebratory energy matching their joy.",
    "curious_follow_up": "The emotional cue is subtle or ambiguous; ask a brief, curious clarifying question.",
    "concise_neutral": "Respond concisely, helpfully, and naturally.",
}


class LocalResponseStreamer:
    """Streams grounded character text from local Ollama (qwen2.5:1.5b)."""

    def __init__(self, model: str = LLM_MODEL, url: str = OLLAMA_URL) -> None:
        self.model = model
        self.url = url

    def stream_response(
        self,
        utterance: str,
        state: EmotionState,
        history: List[str],
    ) -> Iterator[Tuple[str, float]]:
        """Yields (token_text, elapsed_ms_since_call) as tokens arrive."""
        hist_str = "\n".join(history[-4:]) if history else "None"
        style = STRATEGY_INSTRUCTIONS.get(state.strategy, "Respond naturally.")
        dominant_mod = max(state.modality_weights, key=state.modality_weights.get)

        prompt = (
            f"You are Sentia, an emotion-aware character robot.\n"
            f"Recent conversation:\n{hist_str}\n\n"
            f"User just said: \"{utterance}\"\n"
            f"Detected MELD emotion: {state.emotion} (confidence={state.confidence:.2f}, "
            f"primary cue={dominant_mod}).\n"
            f"RL-selected strategy: {state.strategy} — {style}\n"
            f"Reply in 1-2 short, natural spoken sentences."
        )

        t0 = time.time()
        try:
            with requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": True},
                stream=True,
                timeout=30,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line.decode("utf-8"))
                    tok = data.get("response", "")
                    if tok:
                        yield tok, (time.time() - t0) * 1000.0
                    if data.get("done"):
                        break
        except Exception as exc:
            yield f"[Local LLM unavailable: {exc}]", (time.time() - t0) * 1000.0