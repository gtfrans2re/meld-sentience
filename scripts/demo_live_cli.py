import os
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from sentience_core.pipeline import SentiencePipeline


def open_camera() -> Optional[cv2.VideoCapture]:
    env_idx = os.getenv("CAMERA_INDEX")
    candidates = [int(env_idx)] if env_idx is not None else [
        int(p.name.replace("video", ""))
        for p in sorted(Path("/dev").glob("video*"), key=lambda x: int(x.name.replace("video", "")), reverse=True)
        if p.name.replace("video", "").isdigit()
    ]
    for idx in candidates:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened() and cap.read()[0]:
            print(f"[LiveCLI] Webcam ready at /dev/video{idx}")
            return cap
        cap.release()
    print("[LiveCLI] No V4L2 webcam found; running Text + Audio mode.")
    return None


def main() -> None:
    pipe = SentiencePipeline()
    whisper = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    cap = open_camera()

    print("\n=== MELD-Sentience Live Tri-Modal CLI ===")
    print("Press ENTER to record 3s of mic + webcam, type text directly, or 'q' to quit.\n")

    try:
        while True:
            user_in = input("You (Enter=mic, text, q=quit): ").strip()
            if user_in.lower() == "q":
                break

            frame = None
            if cap is not None:
                ok, f = cap.read()
                if ok:
                    frame = f

            audio_np = None
            if not user_in:
                print("  Listening (3s)...")
                rec = sd.rec(int(3.0 * 16000), samplerate=16000, channels=1, dtype="float32")
                sd.wait()
                audio_np = rec[:, 0]
                segs, _ = whisper.transcribe(audio_np, language="en", beam_size=1)
                user_in = " ".join(s.text.strip() for s in segs).strip()
                print(f"  Heard: \"{user_in}\"")
                if not user_in:
                    continue

            state, stream = pipe.process_turn(text=user_in, audio=audio_np, vision=frame)
            print(f"  Emotion : {state.emotion} ({state.confidence:.2f}) | RL Strategy: {state.strategy} | Modality Weights: {state.modality_weights} | {state.state_latency_ms:.0f} ms")
            print("  Sentia  : ", end="", flush=True)
            for tok, _ in stream:
                print(tok, end="", flush=True)
            print("\n")
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()