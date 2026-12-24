
import numpy as np



# 1. BANDIT ENVIRONMENT


class Bandit:

    def __init__(self, k=10, rng=None, mean=0.0, nonstationary=False):

        self.k = k
        self.rng = np.random.default_rng() if rng is None else rng
        self.nonstationary = nonstationary

        if self.nonstationary:
            self.q_star = np.zeros(k)
        else:
            self.q_star = self.rng.normal(mean, 1, size=k)

        self.best = int(np.argmax(self.q_star))

    def pull(self, a):
        return self.rng.normal(self.q_star[a], 1)

    def drift(self):
        if self.nonstationary:
            self.q_star += self.rng.normal(0, 0.01, size=self.k)
            self.best = int(np.argmax(self.q_star))

    @staticmethod
    def argmax_random(x, rng):

        max_value = np.max(x)
        candidates = np.flatnonzero(x == max_value)

        return int(rng.choice(candidates))



# 2. BASE AGENT

class Agent:

    def __init__(self, k, rng):

        self.k = k
        self.rng = rng
        self.reset()

    def reset(self):
        raise NotImplementedError

    def select(self, t):
        raise NotImplementedError

    def update(self, a, r, t):
        raise NotImplementedError



# 3. EPSILON-GREEDY


class EpsilonGreedy(Agent):

    def __init__(self, k, rng, eps=0.1, q0=0.0):

        self.eps = eps
        self.q0 = q0

        super().__init__(k, rng)

    def reset(self):

        self.Q = np.full(self.k, self.q0)
        self.N = np.zeros(self.k)

    def select(self, t):

        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.k))

        return Bandit.argmax_random(self.Q, self.rng)

    def update(self, a, r, t):

        self.N[a] += 1

        self.Q[a] += (r - self.Q[a]) / self.N[a]



# 4. UPPER CONFIDENCE BOUND (UCB)


class UCB(Agent):

    def __init__(self, k, rng, c=2.0):

        self.c = c

        super().__init__(k, rng)

    def reset(self):

        self.Q = np.zeros(self.k)
        self.N = np.zeros(self.k)

    def select(self, t):

        # Give unselected actions infinite priority
        ucb_values = np.full(self.k, np.inf)

        selected = self.N > 0

        ucb_values[selected] = (
            self.Q[selected]
            + self.c * np.sqrt(
                np.log(max(t, 1)) / self.N[selected]
            )
        )

        return Bandit.argmax_random(ucb_values, self.rng)

    def update(self, a, r, t):

        self.N[a] += 1

        self.Q[a] += (r - self.Q[a]) / self.N[a]


# 5. GRADIENT BANDIT


class GradientBandit(Agent):

    def __init__(self, k, rng, alpha=0.1):

        self.alpha = alpha

        super().__init__(k, rng)

    def reset(self):

        self.H = np.zeros(self.k)
        self.avg_reward = 0.0
        self.N = 0

    def probabilities(self):

        # Softmax with numerical stability
        exp_H = np.exp(self.H - np.max(self.H))

        return exp_H / np.sum(exp_H)

    def select(self, t):

        probs = self.probabilities()

        return int(self.rng.choice(self.k, p=probs))

    def update(self, a, r, t):

        probs = self.probabilities()

        # Reward relative to baseline
        advantage = r - self.avg_reward

        # Update action preferences
        one_hot = np.zeros(self.k)
        one_hot[a] = 1

        self.H += self.alpha * advantage * (one_hot - probs)

        # Update average reward baseline
        self.N += 1
        self.avg_reward += (r - self.avg_reward) / self.N



# 6. GAUSSIAN THOMPSON SAMPLING


class GaussianThompson(Agent):

    def reset(self):

        # Prior: q*(a) ~ N(0, 1)
        self.N = np.zeros(self.k)
        self.reward_sum = np.zeros(self.k)

        self.posterior_mean = np.zeros(self.k)
        self.posterior_var = np.ones(self.k)

    def select(self, t):

        # Sample an estimated value from each posterior
        samples = self.rng.normal(
            self.posterior_mean,
            np.sqrt(self.posterior_var)
        )

        return int(np.argmax(samples))

    def update(self, a, r, t):

        self.N[a] += 1
        self.reward_sum[a] += r

        # Posterior for unit-variance Gaussian observations
        self.posterior_var[a] = 1.0 / (1.0 + self.N[a])

        self.posterior_mean[a] = (
            self.reward_sum[a] / (1.0 + self.N[a])
        )



# 7. RUN EXPERIMENT

def run_experiment(
    make_agent,
    runs=2000,
    steps=1000,
    k=10,
    seed=0,
    nonstationary=False
):

    all_rewards = np.zeros((runs, steps))
    all_optimal = np.zeros((runs, steps))

    for run in range(runs):

        # Separate random generators for environment and agent
        seed_sequence = np.random.SeedSequence(seed + run)
        bandit_seed, agent_seed = seed_sequence.spawn(2)

        bandit_rng = np.random.default_rng(bandit_seed)
        agent_rng = np.random.default_rng(agent_seed)

        bandit = Bandit(
            k=k,
            rng=bandit_rng,
            nonstationary=nonstationary
        )

        agent = make_agent(k, agent_rng)

        for t in range(1, steps + 1):

            # Agent selects an action
            action = agent.select(t)

            # Environment provides reward
            reward = bandit.pull(action)

            # Agent learns from reward
            agent.update(action, reward, t)

            # Record results before the environment drifts
            all_rewards[run, t - 1] = reward
            all_optimal[run, t - 1] = (
                action == bandit.best
            )

            # Update non-stationary environment
            bandit.drift()

    # Average results over all runs
    avg_reward = np.mean(all_rewards, axis=0)

    pct_optimal = 100 * np.mean(all_optimal, axis=0)

    return avg_reward, pct_optimal
