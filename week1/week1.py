
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import gymnasium as gym
'''
from bandits import (
    EpsilonGreedy,
    UCB,
    GradientBandit,
    GaussianThompson,
    run_experiment
)

# Different agents to compare
agents = {
    "greedy": lambda k, rng: EpsilonGreedy(k, rng, eps=0.0),

    "eps=0.1": lambda k, rng: EpsilonGreedy(k, rng, eps=0.1),

    "eps=0.01": lambda k, rng: EpsilonGreedy(k, rng, eps=0.01),

    "optimistic": lambda k, rng: EpsilonGreedy(k, rng, eps=0.0, q0=5.0),

    "UCB": lambda k, rng: UCB(k, rng, c=2.0),

    "gradient": lambda k, rng: GradientBandit(k, rng, alpha=0.1),

    "Thompson": lambda k, rng: GaussianThompson(k, rng),
}

# Create results folder if it does not exist
Path("results").mkdir(exist_ok=True)

# Create two graphs
fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(8, 8),
    sharex=True
)

# Run experiments for each agent
for name, make in agents.items():

    avg_r, pct = run_experiment(make, runs=2000)

    print(
        f"{name:16s} "
        f"reward {avg_r[-100:].mean():.2f} "
        f"optimal {pct[-100:].mean():.1f}%"
    )

    ax1.plot(avg_r, label=name)
    ax2.plot(pct, label=name)

# Graph labels
ax1.set_ylabel("Average reward")
ax2.set_ylabel("% optimal action")
ax2.set_xlabel("Steps")

ax1.legend()
ax2.legend()

fig.tight_layout()

# Save graph
fig.savefig("results/bandits.png", dpi=150)

plt.show()

'''




# DYNAMIC PROGRAMMING EXPERIMENTS

import gymnasium as gym

from dp import (
    gridworld_4x4,
    mdp_matrices,
    policy_evaluation_exact,
    policy_evaluation_loop,
    policy_evaluation_vector,
    policy_iteration,
    value_iteration,
    run_policy,
    show_policy
)


# 1. GRIDWORLD: POLICY EVALUATION


print("\n" + "=" * 55)
print("GRIDWORLD: POLICY EVALUATION")
print("=" * 55)

P, R = gridworld_4x4()

pi = np.full((16, 4), 0.25)

gamma = 1.0

# Exact evaluation
V_exact = policy_evaluation_exact(P, R, pi, gamma)

# Loop evaluation
V_loop, loop_sweeps = policy_evaluation_loop(
    P, R, pi, gamma
)

# Vector evaluation
V_vector, vector_sweeps = policy_evaluation_vector(
    P, R, pi, gamma
)

print("\nExact evaluation:")
print(V_exact.reshape(4, 4))

print("\nLoop evaluation:")
print(V_loop.reshape(4, 4))

print("Loop sweeps:", loop_sweeps)

print("\nVector evaluation:")
print(V_vector.reshape(4, 4))

print("Vector sweeps:", vector_sweeps)

# Compare all three methods
max_difference = max(
    np.max(np.abs(V_exact - V_loop)),
    np.max(np.abs(V_exact - V_vector)),
    np.max(np.abs(V_loop - V_vector))
)

print("\nMaximum difference:", max_difference)



# 2. GRIDWORLD: POLICY ITERATION AND VALUE ITERATION

print("\n" + "=" * 55)
print("GRIDWORLD: CONTROL")
print("=" * 55)

# Policy Iteration
actions_pi, V_pi, pi_rounds = policy_iteration(
    P, R, gamma
)

print("\nPolicy Iteration:")
print("Improvement rounds:", pi_rounds)
print("Value function:")
print(V_pi.reshape(4, 4))

print("Policy:")
print(show_policy(
    actions_pi,
    "↑→↓←",
    terminal={0, 15}
))


# Value Iteration
actions_vi, V_vi, vi_sweeps = value_iteration(
    P, R, gamma
)

print("\nValue Iteration:")
print("Sweeps:", vi_sweeps)
print("Optimal value function:")
print(V_vi.reshape(4, 4))

print("Optimal policy:")
print(show_policy(
    actions_vi,
    "↑→↓←",
    terminal={0, 15}
))



# 3. FROZENLAKE: POLICY ITERATION AND VALUE ITERATION


print("\n" + "=" * 55)
print("FROZENLAKE")
print("=" * 55)

for name in ("4x4", "8x8"):

    print("\n" + "-" * 40)
    print("FrozenLake:", name)
    print("-" * 40)

    env = gym.make(
        "FrozenLake-v1",
        map_name=name,
        is_slippery=True
    )

    P, R = mdp_matrices(env)

    gamma = 0.99

    # Policy Iteration
    actions_pi, V_pi, pi_rounds = policy_iteration(
        P, R, gamma
    )

    # Value Iteration
    actions_vi, V_vi, vi_sweeps = value_iteration(
        P, R, gamma
    )

    # Compare value functions
    difference = np.max(np.abs(V_pi - V_vi))

    print("\nPolicy Iteration rounds:", pi_rounds)
    print("Value Iteration sweeps:", vi_sweeps)

    print("Maximum |V_PI - V_VI|:", difference)

    # Identify holes and goal as terminal states for display
    desc = env.unwrapped.desc
    terminal_states = [
        s for s, cell in enumerate(desc.flatten())
        if cell in (b"H", b"G")
    ]

    ncol = 4 if name == "4x4" else 8

    # Policy Iteration policy
    print("\nPolicy Iteration policy:")
    print(show_policy(
        actions_pi,
        "←↓→↑",
        terminal=terminal_states,
        ncol=ncol
    ))

    # Value Iteration policy
    print("\nValue Iteration policy:")
    print(show_policy(
        actions_vi,
        "←↓→↑",
        terminal=terminal_states,
        ncol=ncol
    ))

    # Evaluate success rates
    success_pi = run_policy(
        env,
        actions_pi,
        episodes=1000,
        seed=0
    )

    success_vi = run_policy(
        env,
        actions_vi,
        episodes=1000,
        seed=0
    )

    print("\nPolicy Iteration success rate:", success_pi)
    print("Value Iteration success rate:", success_vi)

    env.close()



# 4. GAMMA EXPERIMENT: FROZENLAKE 4x4

print("\n" + "=" * 55)
print("GAMMA EXPERIMENT: FROZENLAKE 4x4")
print("=" * 55)

env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True
)

P, R = mdp_matrices(env)

desc = env.unwrapped.desc

terminal_states = [
    s for s, cell in enumerate(desc.flatten())
    if cell in (b"H", b"G")
]

for gamma in (0.5, 0.9, 0.99):

    actions, V, sweeps = value_iteration(
        P, R, gamma
    )

    success_rate = run_policy(
        env,
        actions,
        episodes=1000,
        seed=0
    )

    print("\nGamma:", gamma)
    print("Sweeps:", sweeps)

    print("Policy:")
    print(show_policy(
        actions,
        "←↓→↑",
        terminal=terminal_states,
        ncol=4
    ))

    print("Success rate:", success_rate)

env.close()
