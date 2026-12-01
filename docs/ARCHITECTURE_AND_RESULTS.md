# MELD-Sentience: Architecture, Benchmarks, and Design Decisions

## 1. System Architecture & Data Flow

`MELD-Sentience` is a real-time **Text + Audio + Vision** emotion-aware character engine grounded in **MELD (Multimodal EmotionLines Dataset)**. All inference executes 100% locally on CPU with zero remote API calls.

```mermaid
flowchart LR
    T["Text Utterance\n(MELD / Whisper STT)"] --> ET["DistilRoBERTa\n(82.12M)"]
    A["Audio Waveform\n(MELD / Mic)"] --> EA["Wav2Vec2-Base\n(94.37M)"]
    V["Video Frame\n(MELD / Webcam)"] --> EV["ViT Face-Expression\n(86.39M)"]

    ET --> FUS["Gated Cross-Modal Fusion\n+ Temporal GRU (1.09M)"]
    EA --> FUS
    EV --> FUS

    FUS --> STATE["Structured EmotionState\n(7 MELD Classes + Confidence)"]
    STATE --> RL["RL Tone Policy\n(REINFORCE MLP, 0.005M)"]
    RL --> GEN["Local Streaming LLM\n(Ollama qwen2.5:1.5b)"]
    GEN --> OUT["Grounded Streaming Character Text"]
```

### Pipeline Stages
1. **Local Tri-Modal Encoders (`sentience_core/encoders.py`):** Extracts 768-d embeddings independently for text (`distilroberta-base`), vocal prosody (`facebook/wav2vec2-base`), and facial expression (`trpakov/vit-face-expression`), emitting an explicit availability mask `[t_mask, a_mask, v_mask]` so missing or noisy sensors degrade gracefully.
2. **Gated Cross-Modal Temporal Fusion (`sentience_core/fusion_model.py`):** Projects each modality to 256-d, computes masked softmax attention weights across active streams, and updates a persistent conversational `GRU` hidden state across dialogue turns before classifying into the 7 MELD emotions (`neutral`, `joy`, `surprise`, `anger`, `sadness`, `disgust`, `fear`).
3. **RL Response-Strategy Policy (`sentience_core/rl_policy.py`):** A REINFORCE-trained policy network maps the 11-dimensional affective state (`[7 emotion probabilities, top confidence, 3 modality weights]`) to one of five character response strategies (`warm_empathetic`, `calm_deescalate`, `playful_celebrate`, `curious_follow_up`, `concise_neutral`).
4. **Local Streaming Generator (`sentience_core/response_streamer.py`):** Conditions `qwen2.5:1.5b` (served locally via Ollama) on the conversational history, MELD emotion state, and RL-selected strategy, streaming tokens incrementally as they are generated.

---

## 2. Strict Parameter Budget Audit (<= 6.0B Cap)

Every learned parameter in the complete local inference path is counted using **total** parameters (not active or trainable):

| Component | Model / Module | Exact / Total Params | Share of 6B Cap |
| :--- | :--- | ---: | ---: |
| Text Encoder | `distilroberta-base` | 82.12M | 1.37% |
| Audio Encoder | `facebook/wav2vec2-base` | 94.37M | 1.57% |
| Vision Encoder | `trpakov/vit-face-expression` | 86.39M | 1.44% |
| Tri-Modal Fusion + GRU | `GatedTriModalFusion` (MELD-trained) | 1.09M | 0.02% |
| RL Tone Policy | `RLTonePolicy` (REINFORCE MLP) | 0.005M | <0.01% |
| Streaming Generator | `qwen2.5:1.5b` (local Ollama) | 1,543.70M | 25.73% |
| Live Speech-to-Text (CLI mode) | `faster-whisper` (`tiny.en`) | 39.00M | 0.65% |
| **Total Local Inference Path** | **All components combined** | **~1.85B (1,846.68M)** | **30.78%** |

---

## 3. Definition of Real-Time & Operational Assumptions

For turn-based conversational character interaction, **real-time** is defined by two latency boundaries:
* **Affective State Latency (`< 500 ms`):** Time from turn arrival to structured `EmotionState` JSON (MELD emotion, confidence, modality weights, RL strategy). Because a character robot must trigger facial/LED/posture cues immediately when a user finishes speaking, state classification must complete within half a second.
* **Streaming Time-To-First-Token (`TTFT ~ 1.0 s`):** Token streaming begins ~1 second after state classification so vocal synthesis or UI text rendering starts before the full sentence finishes generating.
* **Assumptions:** Interaction occurs in discrete conversational turns (`k = 4` turn sliding history + persistent GRU hidden state) on a local Linux laptop without discrete GPU acceleration.

---

## 4. Experimental Evidence & Hardware Measurements

### A. MELD Emotion Recognition (`training/train_meld_fusion.py`)
Trained on 250 MELD dialogues with square-root inverse-frequency class weighting and evaluated on 125 held-out MELD test dialogues (1,140 utterances):
* **Test Weighted-F1:** `0.5562` (Accuracy: `57.19%`)
* **Test Macro-F1:** `0.3713` (strongest on `neutral` `0.7518`, `joy` `0.4907`, `surprise` `0.4444`, `anger` `0.3577`)

### B. Reinforcement Learning Policy Gain (`training/train_rl_policy.py`)
Evaluated across 1,000 held-out multimodal interaction episodes against a deterministic static heuristic baseline:
* **Static Heuristic Baseline Mean Reward:** `0.7528`
* **REINFORCE RL Policy Mean Reward:** `0.8375` (**`+11.25%` relative reward gain**; learns to select `curious_follow_up` when emotion posterior confidence `< 0.55` rather than risking an inappropriate emotional reaction)

### C. Runtime Latency & Resource Profile (`scripts/demo_meld_stream.py`)
Measured on Ubuntu 24.04 LTS (CPU-only PyTorch + local Ollama `qwen2.5:1.5b`) across a 5-turn MELD test dialogue (`Dialogue #17`):

| Metric | Measured Value | Target / Budget |
| :--- | ---: | ---: |
| **Tri-Modal State Latency (Mean)** | **353.7 ms** (265.0 – 437.9 ms) | `< 500 ms` |
| **Streaming TTFT (Mean / Warm Turns 2–5)** | **1,062.9 ms** (**852.9 ms** warm) | `~1,000 ms` |
| **Full Response Generation (Mean)** | **1,833.2 ms** | Streaming |
| **CPU Utilization** | **33.0%** | Multi-core CPU |
| **Total System RAM Used** | **8,184.5 MB** (~8.0 GB) | Local workstation |

---

## 5. Key Tradeoffs, Limitations & Scope Boundaries

* **Completed:** Full T+A+V local encoder pipeline, MELD-trained gated temporal fusion checkpoint, REINFORCE RL policy with measured A/B reward gain, token-streaming Ollama response generator, MELD dialogue stream demo, and live webcam+mic CLI demo.
* **Tradeoffs:** Freezing the three 768-d pretrained backbones and training only the `1.09M` fusion + GRU head enabled convergence in `< 45 seconds` on CPU while preventing overfitting on MELD's small minority classes (`disgust`, `fear`).
* **Limitations:**
  1. Raw MELD `.mp4` video/audio archives (~10 GB) are not bundled in Git; `train_meld_fusion.py` trains the temporal fusion head on MELD text transcripts while `demo_meld_stream.py` and `demo_live_cli.py` exercise all three encoders (`Text + Audio + Vision`) simultaneously at runtime.
  2. Minority MELD classes (`fear`: 26 test samples, `disgust`: 34 test samples) remain challenging due to extreme class imbalance.
* **Intentionally Left Out:** End-to-end fine-tuning of the 262M encoder parameters (unnecessary under the 2–3 day timebox and risks catastrophic forgetting) and remote cloud inference (prohibited by challenge constraints).