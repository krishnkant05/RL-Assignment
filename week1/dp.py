
import numpy as np



# 1. GRIDWORLD 4x4


def gridworld_4x4():
    """Sutton & Barto Example 4.1.
    Returns P (16,4,16), R (16,4).
    Actions: 0=up, 1=right, 2=down, 3=left.
    """

    nS = 16
    nA = 4

    P = np.zeros((nS, nA, nS))
    R = np.full((nS, nA), -1.0)

    terminal = [0, 15]

    # Terminal states
    for s in terminal:
        R[s, :] = 0

    # Movement directions
    directions = [
        (-1, 0),  # Up
        (0, 1),   # Right
        (1, 0),   # Down
        (0, -1)   # Left
    ]

    for s in range(nS):

        if s in terminal:
            continue

        row = s // 4
        col = s % 4

        for a in range(nA):

            dr, dc = directions[a]

            next_row = row + dr
            next_col = col + dc

            # Off-grid movement: stay in the same state
            if not (0 <= next_row < 4 and 0 <= next_col < 4):
                next_row = row
                next_col = col

            next_state = next_row * 4 + next_col

            # No transition entry when moving into terminal
            if next_state not in terminal:
                P[s, a, next_state] = 1.0

    return P, R



# 2. CONVERT GYMNASIUM ENVIRONMENT INTO P AND R


def mdp_matrices(env):
    """Read Gymnasium's env.unwrapped.P into the same (P, R) format."""

    mdp = env.unwrapped.P

    nS = env.observation_space.n
    nA = env.action_space.n

    P = np.zeros((nS, nA, nS))
    R = np.zeros((nS, nA))

    for s in range(nS):
        for a in range(nA):

            for prob, next_state, reward, terminated in mdp[s][a]:

                # Expected immediate reward
                R[s, a] += prob * reward

                # Ignore transitions into terminal states
                if not terminated:
                    P[s, a, next_state] += prob

    return P, R


# 3. POLICY MATRICES

def policy_matrices(P, R, pi):
    """pi (nS,nA) → P_pi (nS,nS), r_pi (nS,)."""

    P_pi = np.einsum('sa,san->sn', pi, P)

    r_pi = np.sum(pi * R, axis=1)

    return P_pi, r_pi


# 4. EXACT POLICY EVALUATION

def policy_evaluation_exact(P, R, pi, gamma):
    """Solve (I - gamma * P_pi) V = r_pi."""

    P_pi, r_pi = policy_matrices(P, R, pi)

    nS = P.shape[0]

    I = np.eye(nS)

    V = np.linalg.solve(
        I - gamma * P_pi,
        r_pi
    )

    return V


# 5. POLICY EVALUATION USING LOOPS

def policy_evaluation_loop(P, R, pi, gamma, theta=1e-10):
    """In-place sweeps. Return (V, number of sweeps)."""

    nS, nA = R.shape

    V = np.zeros(nS)

    sweeps = 0

    while True:

        delta = 0

        sweeps += 1

        for s in range(nS):

            old_value = V[s]

            new_value = 0

            for a in range(nA):

                new_value += pi[s, a] * (
                    R[s, a] + gamma * np.dot(P[s, a], V)
                )

            V[s] = new_value

            delta = max(delta, abs(old_value - V[s]))

        if delta < theta:
            break

    return V, sweeps


# 6. POLICY EVALUATION USING VECTORS

def policy_evaluation_vector(P, R, pi, gamma, theta=1e-10):
    """V ← r_pi + gamma * P_pi @ V until change is below theta.
    Return (V, sweeps).
    """

    P_pi, r_pi = policy_matrices(P, R, pi)

    nS = P.shape[0]

    V = np.zeros(nS)

    sweeps = 0

    while True:

        new_V = r_pi + gamma * (P_pi @ V)

        sweeps += 1

        delta = np.max(np.abs(new_V - V))

        V = new_V

        if delta < theta:
            break

    return V, sweeps


 
# 7. GREEDY POLICY


def greedy_policy(P, R, V, gamma):

    nS, nA = R.shape

    Q = R + gamma * np.einsum('san,n->sa', P, V)

    pi = np.zeros((nS, nA))

    for s in range(nS):

        best_actions = np.flatnonzero(
            np.isclose(Q[s], np.max(Q[s]))
        )

        pi[s, best_actions] = 1.0 / len(best_actions)

    return pi, Q


# 8. POLICY ITERATION


def policy_iteration(P, R, gamma):

    nS, nA = R.shape

    pi = np.ones((nS, nA)) / nA

    rounds = 0

    while True:

        rounds += 1

        V = policy_evaluation_exact(P, R, pi, gamma)

        new_pi, Q = greedy_policy(P, R, V, gamma)

        old_actions = np.argmax(pi, axis=1)
        new_actions = np.argmax(new_pi, axis=1)

        changes = np.sum(old_actions != new_actions)

        print(
            f"Round {rounds}: "
            f"{changes} states changed their actions"
        )

        if rounds > 1 and np.array_equal(old_actions, new_actions):
            pi = new_pi
            break

        pi = new_pi

    return new_actions, V, rounds


# 9. VALUE ITERATION

def value_iteration(P, R, gamma, tol=1e-10):
    """Return (best action per state (nS,), V*, number of sweeps)."""

    nS, nA = R.shape

    V = np.zeros(nS)

    sweeps = 0

    while True:

        # Calculate Q values for all state-action pairs
        Q = R + gamma * np.einsum('san,n->sa', P, V)

        # Bellman optimality update
        new_V = np.max(Q, axis=1)

        sweeps += 1

        delta = np.max(np.abs(new_V - V))

        V = new_V

        if delta < tol:
            break

    # Extract optimal actions
    Q = R + gamma * np.einsum('san,n->sa', P, V)

    actions = np.argmax(Q, axis=1)

    return actions, V, sweeps


# 10. RUN POLICY IN GYMNASIUM ENVIRONMENT

def run_policy(env, actions, episodes=1000, seed=0):
    """Play episodes with a fixed action per state.
    Return the average return.
    """

    total_returns = []

    for ep in range(episodes):

        state, info = env.reset(seed=seed + ep)

        done = False

        episode_return = 0

        while not done:

            # Select action based on current state
            a = int(actions[state])

            # Perform action
            next_state, reward, terminated, truncated, info = env.step(a)

            episode_return += reward

            state = next_state

            done = terminated or truncated

        total_returns.append(episode_return)

    return np.mean(total_returns)



# 11. DISPLAY POLICY

def show_policy(actions, arrows, terminal=(), ncol=4):
    """Text picture of a policy.
    GridWorld: arrows="↑→↓←".
    FrozenLake: arrows="←↓→↑".
    """

    cells = [
        "*" if s in terminal else arrows[a]
        for s, a in enumerate(actions)
    ]

    return "\n".join(
        " ".join(cells[i:i + ncol])
        for i in range(0, len(cells), ncol)
    )





if __name__ == "__main__":

    P, R = gridworld_4x4()

    gamma = 1.0

    print("P shape:", P.shape)
    print("R shape:", R.shape)

    # Uniform random policy
    pi = np.ones((16, 4)) / 4

    # Compare policy evaluation methods
    V_exact = policy_evaluation_exact(P, R, pi, gamma)

    V_loop, loop_sweeps = policy_evaluation_loop(
        P, R, pi, gamma
    )

    V_vector, vector_sweeps = policy_evaluation_vector(
        P, R, pi, gamma
    )

    print("\nExact evaluation:")
    print(V_exact.reshape(4, 4))

    print("\nLoop evaluation:")
    print(V_loop.reshape(4, 4))
    print("Sweeps:", loop_sweeps)

    print("\nVector evaluation:")
    print(V_vector.reshape(4, 4))
    print("Sweeps:", vector_sweeps)

    # Policy iteration
    actions, V, rounds = policy_iteration(P, R, gamma)

    print("\nPolicy Iteration:")
    print(show_policy(actions, "↑→↓←", terminal=(0, 15)))
    print("Improvement rounds:", rounds)

    # Value iteration
    actions, V, sweeps = value_iteration(P, R, gamma)

    print("\nValue Iteration:")
    print(show_policy(actions, "↑→↓←", terminal=(0, 15)))
    print("Sweeps:", sweeps)