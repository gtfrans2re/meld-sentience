import json
from pathlib import Path
import numpy as np
import torch

from sentience_core.rl_policy import RLTonePolicy, STRATEGIES
from sentience_core.schemas import MELD_EMOTIONS

ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = ROOT / "checkpoints" / "rl_tone_policy.pt"
LOG_PATH = ROOT / "logs" / "rl_eval_metrics.json"

# Static heuristic baseline (ignores confidence & multimodal uncertainty)
STATIC_MAP = {
    "neutral": "concise_neutral",
    "joy": "playful_celebrate",
    "surprise": "curious_follow_up",
    "anger": "calm_deescalate",
    "sadness": "warm_empathetic",
    "disgust": "calm_deescalate",
    "fear": "warm_empathetic",
}


def sample_interaction_state(rng: np.random.Generator):
    """Simulates realistic multimodal emotion posteriors with varying confidence & modality noise."""
    emo_idx = int(rng.integers(0, len(MELD_EMOTIONS)))
    # Mix of sharp (high confidence) and ambiguous (low confidence) posteriors
    alpha = np.full(len(MELD_EMOTIONS), 0.25)
    high_conf = rng.random() > 0.35
    alpha[emo_idx] = rng.uniform(4.0, 9.0) if high_conf else rng.uniform(0.8, 2.0)
    probs = rng.dirichlet(alpha)
    conf = float(probs.max())

    # Modality gating weights (text, audio, vision)
    mod_w = rng.dirichlet([1.5, 1.0, 1.0])
    state = np.concatenate([probs, [conf], mod_w]).astype(np.float32)
    return state, int(probs.argmax()), conf


def compute_reward(pred_emo_idx: int, conf: float, action_idx: int) -> float:
    """
    Character interaction reward:
    - When confidence < 0.55, asking a curious_follow_up avoids confident emotional misfires (+1.0).
    - Otherwise, matching the appropriate empathetic/de-escalation/celebration tone yields +1.0.
    - High-energy celebration during anger/sadness/fear is heavily penalized (-1.0).
    """
    emo = MELD_EMOTIONS[pred_emo_idx]
    act = STRATEGIES[action_idx]

    if conf < 0.55:
        return 1.0 if act == "curious_follow_up" else (-0.2 if act == "concise_neutral" else -0.6)

    if act == STATIC_MAP[emo]:
        return 1.0
    if emo in ("anger", "sadness", "fear") and act == "playful_celebrate":
        return -1.0
    if emo in ("sadness", "fear") and act == "calm_deescalate":
        return 0.4
    return -0.3


def main() -> None:
    rng = np.random.default_rng(42)
    policy = RLTonePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)

    batch_size = 64
    steps = 1500
    running_baseline = 0.0

    for step in range(1, steps + 1):
        states, emos, confs = [], [], []
        for _ in range(batch_size):
            s, e, c = sample_interaction_state(rng)
            states.append(s)
            emos.append(e)
            confs.append(c)

        s_tensor = torch.tensor(np.array(states), dtype=torch.float32)
        logits = policy(s_tensor)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()

        rewards = torch.tensor(
            [compute_reward(e, c, int(a.item())) for e, c, a in zip(emos, confs, actions)],
            dtype=torch.float32,
        )
        mean_r = float(rewards.mean().item())
        running_baseline = 0.9 * running_baseline + 0.1 * mean_r
        advantages = rewards - running_baseline

        loss = -(dist.log_prob(actions) * advantages).mean() - 0.01 * dist.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"[TrainRL] Step {step:03d}/{steps} | Mean Reward: {mean_r:.3f}")

    # Held-out A/B evaluation: RL Policy vs Static Heuristic Baseline
    eval_rng = np.random.default_rng(999)
    n_eval = 1000
    rl_rewards, static_rewards = [], []
    policy.eval()
    with torch.no_grad():
        for _ in range(n_eval):
            s, e, c = sample_interaction_state(eval_rng)
            rl_act = int(policy(torch.tensor(s).unsqueeze(0)).argmax(dim=-1).item())
            st_act = STRATEGIES.index(STATIC_MAP[MELD_EMOTIONS[e]])
            rl_rewards.append(compute_reward(e, c, rl_act))
            static_rewards.append(compute_reward(e, c, st_act))

    rl_mean = float(np.mean(rl_rewards))
    st_mean = float(np.mean(static_rewards))
    gain_pct = ((rl_mean - st_mean) / max(abs(st_mean), 1e-6)) * 100.0

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), CKPT_PATH)

    metrics = {
        "eval_episodes": n_eval,
        "static_baseline_reward": round(st_mean, 4),
        "rl_policy_reward": round(rl_mean, 4),
        "relative_gain_percent": round(gain_pct, 2),
        "rl_params": policy.parameter_count(),
    }
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== RL Policy vs Static Heuristic (1,000 held-out turns) ===")
    print(f"Static Baseline Reward : {st_mean:.4f}")
    print(f"RL Policy Reward       : {rl_mean:.4f} (+{gain_pct:.2f}% gain)")
    print(f"Saved checkpoint -> {CKPT_PATH}")


if __name__ == "__main__":
    main()