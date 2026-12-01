import json
from pathlib import Path
import numpy as np
import pandas as pd

from sentience_core.pipeline import SentiencePipeline

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "meld" / "test_sent_emo.csv"
BENCH_PATH = ROOT / "logs" / "runtime_benchmarks.json"


def main() -> None:
    if not TEST_CSV.exists():
        raise FileNotFoundError(
            f"{TEST_CSV} not found. Run training/train_meld_fusion.py first to download MELD."
        )

    df = pd.read_csv(TEST_CSV)
    # Pick a multi-turn dialogue with varied emotions
    dlg_id = int(df["Dialogue_ID"].value_counts().index[0])
    turns = df[df["Dialogue_ID"] == dlg_id].sort_values("Utterance_ID").head(5)

    pipe = SentiencePipeline()
    state_latencies, ttfts, total_gen_ms = [], [], []

    print(f"\n=== Streaming MELD Test Dialogue #{dlg_id} ({len(turns)} turns) ===\n")
    for _, row in turns.iterrows():
        speaker = str(row["Speaker"])
        utterance = str(row["Utterance"])
        gold_emo = str(row["Emotion"]).lower()

        # Pass text + 0.5s ambient audio buffer + blank frame to exercise all 3 encoders
        dummy_audio = np.zeros(8000, dtype=np.float32)
        dummy_frame = np.full((224, 224, 3), 128, dtype=np.uint8)

        state, stream = pipe.process_turn(
            text=utterance,
            audio=dummy_audio,
            vision=dummy_frame,
            speaker=speaker,
        )
        state_latencies.append(state.state_latency_ms)

        print(f"[Turn {state.turn_id}] {speaker}: \"{utterance}\" (MELD gold: {gold_emo})")
        print(f"  State JSON : {state.model_dump_json(include={'emotion', 'confidence', 'strategy', 'modality_weights', 'state_latency_ms'})}")
        print("  Sentia     : ", end="", flush=True)

        first_tok_ms = None
        last_tok_ms = 0.0
        for tok, elapsed_ms in stream:
            if first_tok_ms is None:
                first_tok_ms = elapsed_ms
            last_tok_ms = elapsed_ms
            print(tok, end="", flush=True)
        print(f"\n  [TTFT: {first_tok_ms or 0:.1f} ms | Full Gen: {last_tok_ms:.1f} ms]\n")

        if first_tok_ms is not None:
            ttfts.append(first_tok_ms)
        total_gen_ms.append(last_tok_ms)

    res = pipe.resource_snapshot()
    summary = {
        "dialogue_id": dlg_id,
        "turns": len(turns),
        "mean_state_latency_ms": round(float(np.mean(state_latencies)), 1),
        "mean_ttft_ms": round(float(np.mean(ttfts)), 1) if ttfts else 0.0,
        "mean_full_gen_ms": round(float(np.mean(total_gen_ms)), 1),
        "cpu_percent": res["cpu_percent"],
        "ram_mb": res["ram_mb"],
    }
    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("=== Runtime Benchmark Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()