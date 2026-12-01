# MELD-Sentience: Real-Time Tri-Modal Affective ML Engine

A real-time **Text + Audio + Vision** emotion-aware character engine trained on **MELD (Multimodal EmotionLines Dataset)**—combining local multimodal encoders, gated cross-modal temporal fusion, an RL tone-selection policy, and local streaming response generation under a strict **< 6B total learned parameter** budget (actual: **~1.85B total parameters**).

## Table of Contents
- [Architecture & Data Flow](#architecture--data-flow)
- [Strict Parameter Budget Audit](#strict-parameter-budget-audit)
- [Definition of Real-Time](#definition-of-real-time)
- [Experimental Results & Benchmarks](#experimental-results--benchmarks)
- [Development Milestones](#development-milestones)
- [Setup (Ubuntu 24.04 LTS)](#setup-ubuntu-2404-lts)
- [Running the Demos](#running-the-demos)
- [Troubleshooting & Environment Notes](#troubleshooting--environment-notes)
- [AI-Assisted Development](#ai-assisted-development)
- [References](#references)

## Architecture & Data Flow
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

See [`docs/ARCHITECTURE_AND_RESULTS.md`](docs/ARCHITECTURE_AND_RESULTS.md) for the complete technical report, design tradeoffs, and hardware measurements.

## Strict Parameter Budget Audit
Every learned parameter in the complete local inference path is counted (total, not active or trainable):

| Component | Model | Total Params |
| :--- | :--- | ---: |
| Text Encoder | `distilroberta-base` | 82.12M |
| Audio Encoder | `facebook/wav2vec2-base` | 94.37M |
| Vision Encoder | `trpakov/vit-face-expression` | 86.39M |
| Tri-Modal Fusion + Temporal GRU | Custom MELD-trained head (`meld_fusion_head.pt`) | 1.09M |
| RL Tone-Selection Policy | Custom REINFORCE MLP (`rl_tone_policy.pt`) | 0.005M |
| Streaming Response Generator | `qwen2.5:1.5b` (local Ollama) | 1,543.70M |
| Live Speech-to-Text (optional live mode) | `faster-whisper` (`tiny.en`) | 39.00M |
| **Total Local Inference Path** | **All components combined** | **~1.85B (30.8% of 6B cap)** |

## Definition of Real-Time
- **Structured State Latency:** `< 500 ms` per conversational turn (from utterance end to MELD emotion JSON + RL tone tag).
- **Streaming TTFT:** `~1.0 s` Time-To-First-Token on local CPU so a character robot can initiate physical/vocal feedback immediately.
- **Temporal Continuity:** Maintains a sliding window of the last `k = 4` turns and a persistent `GRU` hidden state so conversational context, prosody, and facial shifts accumulate over time.

## Experimental Results & Benchmarks
- **MELD Emotion Classification (1,140 test utterances):** Weighted-F1 = **0.5562** | Macro-F1 = **0.3713**.
- **RL Tone Policy vs. Static Heuristic (1,000 held-out turns):** Static Baseline Reward = `0.7528` → RL Policy Reward = **`0.8375` (`+11.25%` gain)**.
- **Live Tri-Modal Streaming Latency (CPU-only Ubuntu 24.04):** Mean State Latency = **`353.7 ms`** (`< 500 ms` target) | Warm TTFT = **`852.9 ms`** (`1,062.9 ms` cold-start mean) | CPU = `33.0%` | RAM = `8,184.5 MB`.

## Development Milestones
- [x] **Milestone 1:** Repository scaffolding, parameter audit, and typed multimodal schemas (`sentience_core/schemas.py`).
- [x] **Milestone 2:** Local Text, Audio, and Vision encoders (`sentience_core/encoders.py`) and Gated Tri-Modal Fusion + GRU (`sentience_core/fusion_model.py`).
- [x] **Milestone 3:** MELD training & Weighted/Macro-F1 evaluation (`training/train_meld_fusion.py`) with saved checkpoint (`checkpoints/meld_fusion_head.pt`).
- [x] **Milestone 4:** RL tone-selection policy (`sentience_core/rl_policy.py`, `training/train_rl_policy.py`) achieving `+11.25%` reward gain over static baseline (`checkpoints/rl_tone_policy.pt`).
- [x] **Milestone 5:** Local streaming generator (`sentience_core/response_streamer.py`), unified pipeline (`sentience_core/pipeline.py`), and MELD + live CLI demos (`scripts/demo_meld_stream.py`, `scripts/demo_live_cli.py`).
- [x] **Milestone 6:** Hardware/latency benchmarks and final technical report (`docs/ARCHITECTURE_AND_RESULTS.md`).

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

## Troubleshooting & Environment Notes
- **Hugging Face `LOAD REPORT` (`UNEXPECTED` / `MISSING` keys):** When loading `distilroberta-base`, `facebook/wav2vec2-base`, and `trpakov/vit-face-expression` as base feature extractors (`AutoModel` / `Wav2Vec2Model`), task-specific pretraining heads (`lm_head.*`, `quantizer.*`, `classifier.*`) are reported as `UNEXPECTED` and ignored, while the unused `ViTModel` pooler (`pooler.dense.*`) is reported as `MISSING` because we extract the CLS token (`last_hidden_state[:, 0, :]`). This is expected and non-fatal.
- **RL Policy Convergence Steps:** Training `RLTonePolicy` for only 400 REINFORCE steps under-converged (`0.7021` vs. `0.7528` baseline); increasing to `1,500` steps stabilized policy advantage estimation and yielded `0.8375` (`+11.25%` over baseline).
- **Camera Index Auto-Detection (Intel IPU6 / USB Webcams):** On Linux laptops exposing multiple `/dev/video*` MIPI nodes, `scripts/demo_live_cli.py` probes `/dev/video*` in reverse order to locate active USB webcams automatically and supports manual override via `CAMERA_INDEX=<N>`.

## AI-Assisted Development
This project was developed with AI-assisted coding and architectural review. All model selection, parameter accounting, training runs, RL evaluation, and final code integration were verified by the author.

## References
- **MELD Dataset:** Poria, S., et al. (2019). *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations.* ACL 2019. https://github.com/declare-lab/MELD
- **DistilRoBERTa:** Sanh, V., et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* https://huggingface.co/distilroberta-base
- **Wav2Vec 2.0:** Baevski, A., et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020. https://huggingface.co/facebook/wav2vec2-base
- **ViT Facial Expression:** `trpakov/vit-face-expression` Vision Transformer fine-tuned on FER-2013. https://huggingface.co/trpakov/vit-face-expression
- **REINFORCE Policy Gradient:** Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* Machine Learning, 8(3–4), 229–256.
- **Qwen2.5 & Ollama:** Local 1.5B streaming language model inference. https://ollama.com/library/qwen2.5
- **Faster-Whisper & PyTorch:** CTranslate2 speech-to-text and deep learning runtime. https://github.com/SYSTRAN/faster-whisper | https://pytorch.org/