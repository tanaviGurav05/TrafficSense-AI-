
import random

from src.traffic_env import TrafficEnvironment
from src.rl_agent import QLearningAgent


# ============================================================
# CONFIGURATION
# ============================================================

EPISODES = 5000

STEPS_PER_EPISODE = 5


# ============================================================
# TITLE
# ============================================================

print("========================================")
print("        TrafficSense AI")
print("       Q-LEARNING TRAINING")
print("========================================")


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

env = TrafficEnvironment()


# ============================================================
# CREATE AGENT
# ============================================================

agent = QLearningAgent(
    num_actions=4,
    learning_rate=0.1,
    discount_factor=0.9,
    epsilon=1.0,
    epsilon_decay=0.995,
    epsilon_min=0.01
)


print("\nRL Agent created successfully!")

print(
    f"Training episodes: {EPISODES}"
)


# ============================================================
# GENERATE TRAFFIC
# ============================================================

def generate_traffic():

    # LOW: 0-5
    # MEDIUM: 6-10
    # HIGH: 11-20

    return {
        "North": random.randint(0, 20),
        "South": random.randint(0, 20),
        "East": random.randint(0, 20),
        "West": random.randint(0, 20)
    }


# ============================================================
# TRAINING
# ============================================================

total_rewards = []


for episode in range(
    1,
    EPISODES + 1
):


    # --------------------------------------------------------
    # CREATE TRAFFIC
    # --------------------------------------------------------

    traffic = generate_traffic()


    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    state = env.reset(
        traffic
    )


    episode_reward = 0


    # ========================================================
    # EPISODE
    # ========================================================

    for step in range(
        STEPS_PER_EPISODE
    ):


        # ----------------------------------------------------
        # SELECT ACTION
        # ----------------------------------------------------

        action = agent.select_action(
            state
        )


        # ----------------------------------------------------
        # ENVIRONMENT STEP
        # ----------------------------------------------------

        next_state, reward, done = env.step(
            action
        )


        # ----------------------------------------------------
        # LEARN
        # ----------------------------------------------------

        agent.update(
            state,
            action,
            reward,
            next_state
        )


        # ----------------------------------------------------
        # NEXT STATE
        # ----------------------------------------------------

        state = next_state


        episode_reward += reward


        if done:

            break


    # --------------------------------------------------------
    # DECAY EXPLORATION
    # --------------------------------------------------------

    agent.decay_epsilon()


    total_rewards.append(
        episode_reward
    )


    # ========================================================
    # DISPLAY PROGRESS
    # ========================================================

    if episode % 500 == 0:

        average_reward = (
            sum(
                total_rewards[-500:]
            )
            / 500
        )


        print(
            f"Episode {episode:5d} | "
            f"Average Reward: "
            f"{average_reward:8.2f} | "
            f"Epsilon: "
            f"{agent.epsilon:.3f}"
        )


# ============================================================
# SAVE
# ============================================================

agent.save(
    "q_table.pkl"
)


# ============================================================
# TEST
# ============================================================

print("\n========================================")
print("       TESTING TRAINED RL AGENT")
print("========================================")


test_cases = [

    {
        "North": 5,
        "South": 15,
        "East": 2,
        "West": 4
    },

    {
        "North": 18,
        "South": 5,
        "East": 3,
        "West": 2
    },

    {
        "North": 2,
        "South": 4,
        "East": 16,
        "West": 5
    },

    {
        "North": 3,
        "South": 5,
        "East": 2,
        "West": 17
    },

    {
        "North": 7,
        "South": 14,
        "East": 1,
        "West": 3
    },

    {
        "North": 16,
        "South": 8,
        "East": 5,
        "West": 4
    }
]


correct = 0


# ============================================================
# TEST EACH CASE
# ============================================================

for traffic in test_cases:


    # --------------------------------------------------------
    # GET STATE
    # --------------------------------------------------------

    state = env.reset(
        traffic
    )


    # --------------------------------------------------------
    # GET RL ACTION
    # --------------------------------------------------------

    action = agent.get_best_action(
        state
    )


    # --------------------------------------------------------
    # GET SIGNAL
    # --------------------------------------------------------

    direction = env.actions[
        action
    ]


    # --------------------------------------------------------
    # EXPECTED
    # --------------------------------------------------------

    expected = max(
        traffic,
        key=traffic.get
    )


    # --------------------------------------------------------
    # CHECK
    # --------------------------------------------------------

    if direction == expected:

        result = "CORRECT"

        correct += 1

    else:

        result = "WRONG"


    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print(
        f"\nTraffic: {traffic}"
    )

    print(
        f"State: {state}"
    )

    print(
        f"Expected: GREEN = {expected}"
    )

    print(
        f"RL Decision: GREEN = {direction}"
    )

    print(
        f"Result: {result}"
    )


# ============================================================
# ACCURACY
# ============================================================

accuracy = (
    correct
    /
    len(test_cases)
) * 100


print("\n========================================")

print(
    f"RL Decision Accuracy: "
    f"{accuracy:.2f}%"
)

print(
    f"Correct predictions: "
    f"{correct}/{len(test_cases)}"
)

print("========================================")


# ============================================================
# FINAL
# ============================================================

print(
    "\nRL training completed successfully!"
)

print(
    "Saved model: q_table.pkl"
)

print(
    "\nNext step:"
)

print(
    "Connect the trained RL agent "
    "to YOLO traffic detection."
)

print("========================================")
