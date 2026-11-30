
from src.traffic_env import TrafficEnvironment


print("===================================")
print("TrafficSense AI")
print("RL Environment Test")
print("===================================")


# ========================================================
# CREATE ENVIRONMENT
# ========================================================

env = TrafficEnvironment()


# ========================================================
# TRAFFIC DETECTED BY YOLO
# ========================================================

traffic_counts = {
    "North": 4,
    "South": 15,
    "East": 6,
    "West": 3
}


print("\nYOLO Traffic Detection:")
print("-----------------------")

for direction, count in traffic_counts.items():

    print(
        f"{direction}: {count}"
    )


# ========================================================
# SEND YOLO TRAFFIC TO RL ENVIRONMENT
# ========================================================

state = env.reset(
    traffic_counts
)


print("\nInitial State:")
print(state)


# ========================================================
# RL SELECTS BEST SIGNAL
# ========================================================

action = env.select_best_action()

selected_signal = env.actions[action]


print("\n===================================")
print("RL TRAFFIC SIGNAL DECISION")
print("===================================")


print(
    f"Highest Traffic: "
    f"{selected_signal}"
)


print(
    f"Traffic Count: "
    f"{traffic_counts[selected_signal]}"
)


print(
    f"Selected Action: {action}"
)


print(
    f"\nGREEN SIGNAL: "
    f"{selected_signal} 🟢"
)


# ========================================================
# EXECUTE ACTION
# ========================================================

next_state, reward, done = env.step(
    action
)


print("\nNext State:")
print(next_state)


print("\nReward:")
print(reward)


print("\nEpisode Completed:")
print(done)


# ========================================================
# DISPLAY FINAL ENVIRONMENT
# ========================================================

env.display()


print("\n===================================")
print("RL Environment Test Completed!")
print("===================================")

