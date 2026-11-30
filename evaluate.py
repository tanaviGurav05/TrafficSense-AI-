"""
evaluate.py
Compares the trained RL agent against a simple fixed-timer baseline
controller on the same simulated traffic conditions.

Usage:
    python evaluate.py
"""

import numpy as np
import matplotlib.pyplot as plt

from src.rl_env import TrafficSignalEnv
from src.rl_agent import load_agent


def run_fixed_timer(num_lanes=4, max_steps=100, seed=42):
    """Baseline: cycle through lanes in fixed round-robin order, ignoring density."""
    env = TrafficSignalEnv(num_lanes=num_lanes, max_steps=max_steps, seed=seed)
    obs, _ = env.reset(seed=seed)

    waiting_history = []
    action = 0
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        waiting_history.append(np.sum(env.waiting_time))
        action = (action + 1) % num_lanes  # round-robin: N -> S -> E -> W -> N ...
        if terminated or truncated:
            break

    return waiting_history


def run_rl_agent(model_path="models/traffic_dqn", num_lanes=4, max_steps=100, seed=42):
    """RL agent: picks the lane based on the trained policy each step."""
    env = TrafficSignalEnv(num_lanes=num_lanes, max_steps=max_steps, seed=seed)
    obs, _ = env.reset(seed=seed)
    model = load_agent(model_path)

    waiting_history = []
    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        waiting_history.append(np.sum(env.waiting_time))
        if terminated or truncated:
            break

    return waiting_history


def main():
    fixed_waiting = run_fixed_timer()
    rl_waiting = run_rl_agent()

    print("\n===== Evaluation Results =====")
    print(f"Fixed-timer avg waiting time: {np.mean(fixed_waiting):.2f}")
    print(f"RL agent avg waiting time:    {np.mean(rl_waiting):.2f}")
    print(f"Fixed-timer max waiting time: {np.max(fixed_waiting):.2f}")
    print(f"RL agent max waiting time:    {np.max(rl_waiting):.2f}")

    improvement = (np.mean(fixed_waiting) - np.mean(rl_waiting)) / np.mean(fixed_waiting) * 100
    print(f"\nRL improvement over fixed-timer: {improvement:.1f}% lower average waiting time")

    # Plot comparison
    plt.figure(figsize=(10, 5))
    plt.plot(fixed_waiting, label="Fixed-timer (round-robin)", linestyle="--")
    plt.plot(rl_waiting, label="RL Agent (DQN)")
    plt.xlabel("Simulation step")
    plt.ylabel("Total waiting time across all lanes")
    plt.title("RL Agent vs Fixed-Timer: Total Waiting Time Over Time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation_comparison.png", dpi=150)
    print("\nChart saved to evaluation_comparison.png")


if __name__ == "__main__":
    main()