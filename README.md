# MELD-Sentience: Real-Time Tri-Modal Affective ML Engine

A real-time **Text + Audio + Vision** emotion-aware character engine trained on **MELD (Multimodal EmotionLines Dataset)**—combining local multimodal encoders, gated cross-modal temporal fusion, an RL tone-selection policy, and local streaming response generation under a strict **< 6B total learned parameter** budget (actual: **~1.85B total parameters**).

## Table of Contents
- [Architecture & Data Flow](#architecture--data-flow)
- [Strict Parameter Budget Audit](#strict-parameter-budget-audit)
- [Definition of Real-Time](#definition-of-real-time)
- [Development Milestones](#development-milestones)
- [Setup (Ubuntu 24.04 LTS)](#setup-ubuntu-2404-lts)
- [Running the Demos](#running-the-demos)
- [AI-Assisted Development](#ai-assisted-development)
- [References](#references)

## Architecture & Data Flow
```mermaid
flowchart LR
    T["Text Utterance\n(MELD / Whisper STT)"] --> ET["DistilRoBERTa\n(82.1M)"]
    A["Audio Waveform\n(MELD / Mic)"] --> EA["Wav2Vec2-Base\n(94.4M)"]
    V["Video Frame\n(MELD / Webcam)"] --> EV["ViT Face-Expression\n(85.8M)"]

    ET --> FUS["Gated Cross-Modal Fusion\n+ Temporal GRU (1.2M)"]
    EA --> FUS
    EV --> FUS

    FUS --> STATE["Structured Emotion State\n(7 MELD Classes + Confidence)"]
    STATE --> RL["RL Tone Policy\n(REINFORCE MLP, 0.05M)"]
    RL --> GEN["Local Streaming LLM\n(Ollama qwen2.5:1.5b)"]
    GEN --> OUT["Grounded Streaming Character Text"]
```

## Strict Parameter Budget Audit
Every learned parameter in the complete local inference path is counted (total, not active or trainable):

| Component | Model | Total Params |
| :--- | :--- | ---: |
| Text Encoder | `distilroberta-base` | 82.1M |
| Audio Encoder | `facebook/wav2vec2-base` | 94.4M |
| Vision Encoder | `trpakov/vit-face-expression` | 85.8M |
| Tri-Modal Fusion + Temporal GRU | Custom MELD-trained head | ~1.2M |
| RL Tone-Selection Policy | Custom REINFORCE MLP | ~0.05M |
| Streaming Response Generator | `qwen2.5:1.5b` (local Ollama) | 1,543.7M |
| Live Speech-to-Text (optional live mode) | `faster-whisper` (`tiny.en`) | 39.0M |
| **Total Local Inference Path** | **All components combined** | **~1.85B (30.8% of 6B cap)** |

## Definition of Real-Time
- **Structured State Latency:** `< 500 ms` per conversational turn (from utterance end to MELD emotion JSON + RL tone tag).
- **Streaming TTFT:** `< 1.0 s` Time-To-First-Token on local CPU so a character robot can initiate physical/vocal feedback immediately.
- **Temporal Continuity:** Maintains a sliding window of the last `k = 4` turns so conversational context, prosody, and facial shifts accumulate over time.

## Development Milestones
- [x] **Milestone 1:** Repository scaffolding, parameter audit, and typed multimodal schemas (`sentience_core/schemas.py`).
- [ ] **Milestone 2:** Local Text, Audio, and Vision encoders (`sentience_core/encoders.py`) and Gated Tri-Modal Fusion + GRU (`sentience_core/fusion_model.py`).
- [ ] **Milestone 3:** MELD training & Macro-F1 evaluation (`training/train_meld_fusion.py`) with saved checkpoint.
- [ ] **Milestone 4:** RL tone-selection policy (`sentience_core/rl_policy.py`, `training/train_rl_policy.py`) with measured reward gain vs. static baseline.
- [ ] **Milestone 5:** Local streaming generator (`sentience_core/response_streamer.py`), unified pipeline (`sentience_core/pipeline.py`), and MELD + live CLI demos.
- [ ] **Milestone 6:** Hardware/latency benchmarks and final technical report (`docs/ARCHITECTURE_AND_RESULTS.md`).

## Setup (Ubuntu 24.04 LTS)
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip libportaudio2 portaudio19-dev ffmpeg
curl -fsSL [https://ollama.com/install.sh](https://ollama.com/install.sh) | sh
ollama pull qwen2.5:1.5b

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Demos
```bash
# 1. Stream a MELD dialogue turn-by-turn (Text + Audio + Vision -> State + Streaming Text)
PYTHONPATH=. python3 scripts/demo_meld_stream.py

# 2. Live interactive webcam + microphone + text CLI
PYTHONPATH=. python3 scripts/demo_live_cli.py
```

## AI-Assisted Development
This project was developed with AI-assisted coding and architectural review. All model selection, parameter accounting, training runs, RL evaluation, and final code integration were verified by the author.

## References
- **MELD Dataset:** Poria, S., et al. (2019). *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations.* ACL 2019.
- **DistilRoBERTa:** Sanh, V., et al. (2019). *DistilBERT, a distilled version of BERT.*
- **Wav2Vec 2.0:** Baevski, A., et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020.
- **ViT Facial Expression:** `trpakov/vit-face-expression` (Hugging Face).
- **Qwen2.5 & Ollama:** Local 1.5B streaming language model inference.