---
title: "Deep Q-Learning Without Replay Buffers or Target Networks"
subtitle: "CSCE 642: Reinforcement Learning, Fall 2026"
author:
  - "Nikitha Natarajan (UIN: 937006916)"
  - "Simantini Rembhotkar (UIN: 837005056)"
date: "December 2026"
link-citations: true
header-includes:
  - \usepackage{booktabs}
---

**Video:** <https://youtu.be/bc0oFWm1-5Q>  
**GitHub:** <https://github.com/Nikithanatarajan1312/Deep-Q-Learning-Without-Replay-or-Target-Networks>

<!--
HOW TO EDIT
- Each section is tagged with its owner. Write only in your own sections to avoid merge conflicts.
- Cite with [@key] or @key, where keys are in references.bib, e.g. [@gallici2025pqn; @elsayed2024streaming].
- Math: $\delta_t$ inline, $$ ... $$ for display.
- Figures: ![Caption.](figures/name.png){width=80%}   (put files in report/figures/)
- Build the PDF: bash report/build.sh
-->

# Abstract {.unnumbered}

<!-- OWNER: Nikitha -->
Deep Q-learning usually relies on two extra pieces to stay stable: a replay buffer and a target network. Both cost memory, and both slow down how quickly the agent learns from new data. Two recent methods get rid of them. Stream Q($\lambda$) [@elsayed2024streaming] learns from one transition at a time, using eligibility traces, a bounded step size (ObGD), sparse initialization and normalization of observations and rewards. PQN [@gallici2025pqn] uses LayerNorm, $\lambda$-returns over short rollouts and many parallel environments, which it argues decorrelate the data the way a buffer would. We wanted to know when that second idea breaks down. On MinAtar [@young2019minatar], we reduce PQN's number of parallel environments $N$ from 128 to 1 under a fixed budget of 5M transitions. We also run a controlled version that keeps the number and size of gradient updates the same for every $N$, so that $N$ is not tangled up with how often the network is updated. We compare PQN with DQN [@mnih2015dqn] and Stream Q($\lambda$), and test each streaming component inside PQN at small $N$. Across four games and five seeds per setting, PQN learned at $N=1$ under the controlled schedule, and no run diverged. On Asterix, $N=1$ nearly matched $N=128$ (45.2 vs. 47.3) and reached about 2.7$\times$ DQN's return. On Breakout it lost about 20% (17.7 vs. 21.6). Under PQN's native batching, the apparent effect of $N$ on Breakout turns out to come from the number of gradient updates, which changes 128-fold across $N$. Stream Q($\lambda$) also learned stably from a single environment, but it finished below PQN at $N=1$ on every game (for example, 10.5 vs. 17.7 on Breakout and 14.4 vs. 45.2 on Asterix). Freeway gave the most surprising result: controlled PQN reached 62.0 at $N=1$ but stayed near zero at $N=128$, with the same number of updates. On Seaquest, it reached 44.6 at $N=1$ and 51.8 at $N=128$. Among the streaming components, sparse initialization raised the $N=1$ score on Breakout and Seaquest, while ObGD kept scores low at both step sizes we tried.

# Introduction and Motivation

<!-- OWNER: Nikitha -->
DQN [@mnih2015dqn] made deep value-based reinforcement learning work by adding two stabilizers to Q-learning. The first is a *replay buffer*, which stores past transitions and samples them uniformly for training. The second is a *target network*, a copy of the weights that is updated only every so often and is used to compute the bootstrap targets. Both help with the "deadly triad" of function approximation, bootstrapping and off-policy learning [@sutton2018rl]. They also come at a price. The buffer keeps 100k transitions in memory, so every update learns partly from old data. The target network means new value estimates take thousands of updates to show up in the targets. And an agent that has to learn on a small device, or from a single live stream of experience, may not be able to use either one.

Two recent methods drop both stabilizers, but they go in opposite directions. **Stream Q($\lambda$)** [@elsayed2024streaming] updates after every single transition, with a batch size of one. To stay stable, it uses eligibility traces, ObGD (a step size bounded so that updates do not overshoot), sparse initialization and running normalization of observations and rewards. **PQN** [@gallici2025pqn] keeps minibatch updates, but it collects the data from many parallel environments. It adds LayerNorm to the network and trains on Peng's Q($\lambda$) returns, computed over short rollouts with the current network. Gallici et al. argue that LayerNorm removes the need for a target network, and that parallel environments decorrelate the data so that a buffer is not needed.

That second claim raises a practical question: *how many parallel environments do you actually need?* Many real settings, such as a single robot or an embedded controller, only have one. If PQN still works at $N=1$, then parallelism is just a speed-up and not a requirement, and PQN could be used in the same places as streaming methods. If it fails, the streaming components might be exactly what it is missing. Answering this takes some care, because in PQN's own schedule, changing $N$ also changes how many gradient updates are made and how big each batch is.

**Contributions.** (1) We sweep PQN over $N \in \{128, 32, 8, 2, 1\}$ on MinAtar with a fixed 5M-transition budget, under two conditions: PQN's *native* batching, and a *controlled* schedule that keeps the number and size of updates the same for every $N$. (2) We compare PQN with DQN and Stream Q($\lambda$), using the same network, exploration schedule and budget, and we also report wall-clock time and memory. (3) We add streaming components to PQN at small $N$, one at a time: Watkins-style trace cutting, backward-view traces, ObGD, sparse initialization and normalization.

# Related Work

<!-- OWNER: Simantini (adapt from the literature survey) -->
DQN trains on transitions sampled from a replay buffer and computes its targets with a periodically refreshed target network, which keeps bootstrapping stable [@mnih2015dqn]. Fellows et al. study why target networks make temporal-difference updates more stable [@fellows2023target]. MinAtar gives a small, reproducible benchmark where design choices like these can be tested with many seeds [@young2019minatar].

PQN collects fresh data from parallel environments and uses LayerNorm, with no replay buffer and no target network [@gallici2025pqn]. It builds its targets from short rollouts using Peng's Q($\lambda$) [@kozuno2021peng]. Stream Q($\lambda$) is fully online and updates on one transition at a time. It relies on Watkins eligibility traces, sparse initialization, scaling of the data and an adaptive cap on the size of each update [@elsayed2024streaming; @sutton2018rl]. Our experiments ask how much the number of parallel environments matters for PQN once the number and size of updates are held roughly fixed, and which streaming components carry over to PQN when it has few environments.

Other work removes just one of the two components. CrossQ drops the target network in continuous control by adding batch normalization to the critic, but it still uses a replay buffer [@bhatt2024crossq]. Parallel Q-Learning scales off-policy learning to thousands of simulated environments and still samples from a replay buffer [@li2023pql]. Action Value Gradient learns a policy from one transition at a time, with no batches, target network or replay buffer [@vasan2024avg]. Gradient temporal-difference methods have also been combined with eligibility traces for deep networks [@elelimy2025gradient]. Taken together, this work suggests that normalization and traces can take the place of replay and target networks. That is the setting our comparison of PQN and Stream Q($\lambda$) looks at, on discrete-action MinAtar games.

# Problem Formulation

<!-- OWNER: Nikitha. Describe the MDP and why it is sequential -->

MinAtar [@young2019minatar] has five games: Asterix, Breakout, Freeway, Seaquest and Space Invaders. We train learning agents on Breakout, Asterix, Freeway and Seaquest, and run a random policy on all five. MinAtar keeps the core mechanics of the Atari 2600 games but shrinks them to a $10 \times 10$ grid, which makes multi-seed sweeps affordable on a CPU. Each game is an episodic MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$.

**State.** An observation is $s_t \in \{0,1\}^{10 \times 10 \times C}$, with one binary channel per type of object. For example, Breakout has channels for the paddle, ball, trail and bricks ($C=4$), and Asterix has channels for the player, enemies, gold and trail ($C=4$). Across games, $C$ ranges from 4 to 10. The "trail" channels show where moving objects were on the previous step, so a single frame is close to Markov and we do not stack frames.

**Actions.** We use MinAtar's full action set $\mathcal{A} = \{$no-op, left, up, right, down, fire$\}$, $|\mathcal{A}| = 6$, in every game. Actions that a game does not use behave as no-ops.

**Transitions.** The dynamics are stochastic. Enemies and objects appear at random, and we use *sticky actions* with probability 0.1, meaning that with that probability the environment repeats the previous action instead of the chosen one [@young2019minatar]. An episode ends when the agent loses (for example, by missing the ball in Breakout or getting hit in Asterix) or, in Freeway, when a time limit runs out. Environments reset automatically, so each parallel environment produces an unbroken stream of episodes.

**Reward and discount.** Rewards are sparse and defined by each game, for example +1 for each brick in Breakout and for each piece of gold in Asterix. We do not clip or shape them. The discount is $\gamma = 0.99$. The agent maximizes the expected discounted return $\mathbb{E}\left[\sum_{k \ge 0} \gamma^k r_{t+k+1}\right]$, and we report undiscounted episode returns.

**Why the problem is sequential.** Actions have delayed effects. In Breakout, where the paddle moves now decides whether the ball is returned many steps later. In Asterix, moving into a lane decides whether gold or an enemy reaches the player next. So a reward cannot be credited to the current action alone, and the agent has to estimate long-horizon action values $Q^\ast(s,a)$ by bootstrapping. Off-policy bootstrapping with function approximation is exactly the setting where replay buffers and target networks are normally needed for stability, and that is what this project puts to the test.

# Background

<!-- OWNER: Simantini. Stream Q(lambda), ObGD, traces vs. lambda-returns -->
A Q-network predicts the discounted future reward for each action. At every game step, Stream Q($\lambda$) computes a temporal-difference error $\delta_t$ from the scaled reward, the current network's value for the best next action, and its value for the action that was taken. On a terminal transition, the next-action value is zero. The agent also keeps an eligibility trace $z_t$ of recent action-value gradients, where older contributions decay by $\gamma\lambda$. When the agent takes a non-greedy action, the old trace is cleared before the new gradient is added, and at the end of an episode the trace is cleared after the final update. This way, a new reward can also update the weights tied to earlier actions in the same episode. PQN instead uses forward-view $\lambda$-returns, which build a target for each observation from the rewards that are already in its eight-step rollout [@sutton2018rl; @elsayed2024streaming; @gallici2025pqn].

Overshooting-bounded gradient descent (ObGD) moves the weights in the direction $\delta_t z_t$ with an effective step size of $\min(\alpha,1/[\kappa\max(|\delta_t|,1)\lVert z_t\rVert_1])$. If the trace is zero, the weights do not change. We use sparse initialization and running statistics for the observations. Rewards are scaled by the running standard deviation of a discounted reward sum, tracked separately for each environment and reset after each terminal step. During evaluation, the observation statistics are frozen and we measure the raw game rewards [@elsayed2024streaming].

For the PQN ablation, we replace Adam and gradient clipping with a minibatch version of ObGD. We factor the mean absolute TD error out of the negative mean loss gradient to get a batch trace, and then apply the single-transition cap using that mean absolute error. The backward-view PQN variant plugs its existing mean trace-weighted update direction into the same calculation. With a batch size of one, both reduce to the original single-transition rule.

# Methods

<!-- OWNER: Nikitha. PQN + DQN, controlled vs. native batching -->
All agents use the same Q-network: a $3 \times 3$ convolution with 16 channels, a 128-unit fully connected layer and a linear output over the 6 actions, with LayerNorm before each ReLU. All agents also explore with $\epsilon$-greedy, where $\epsilon$ decays linearly from 1.0 to 0.01 over the first 5% of the 5M-transition budget. This keeps exploration the same for every agent and every $N$.

**DQN** [@mnih2015dqn]. We follow the MinAtar settings of Young and Tian [@young2019minatar]: a replay buffer holding the last 100k transitions, uniform minibatches of 32, one update per environment step after 5k warm-up transitions, a target network copied every 1,000 updates, the Huber loss, and centered RMSProp (step size $2.5 \times 10^{-4}$, $\alpha = 0.95$, $\epsilon = 0.01$). The TD target is $y = r + \gamma (1-d) \max_{a'} Q(s', a'; w^-)$, where $w^-$ are the target-network weights.

**PQN** [@gallici2025pqn]. PQN collects a rollout of $T=8$ steps from each of $N$ parallel environments. It then computes Peng's Q($\lambda$) returns backwards through the rollout using the *current* network, so there is no target network:
$$G_t = r_{t+1} + \gamma (1 - d_{t+1}) \left[\lambda G_{t+1} + (1-\lambda) \max_{a'} Q(s_{t+1}, a'; w)\right], \qquad G_T = \max_{a'} Q(s_T, a'; w),$$
with $\lambda = 0.65$. It fits $Q(s_t, a_t; w)$ to these fixed targets with the loss $\tfrac{1}{2}(G_t - Q(s_t,a_t;w))^2$, using Adam (step size $2.5 \times 10^{-4}$, picked with a sweep) and gradient-norm clipping at 10. Each transition is used once and then thrown away, so there is no replay buffer.

**Controlled vs. native batching.** In PQN's *native* schedule, each rollout of $8N$ transitions gives one gradient update on a batch of $8N$. With a fixed transition budget, changing $N$ therefore changes two things at once: the number of updates (625,000 at $N=1$ but only 4,883 at $N=128$) and the batch size (8 vs. 1,024). We add a *controlled* schedule that fixes both. It makes one update per 128 transitions, always on a minibatch of 128, which gives 39,062 updates for every $N$. For $N \ge 16$, each rollout is shuffled and split into $8N/128$ minibatches. For $N < 16$, we collect consecutive rollouts until 128 transitions are available. The targets are the same in both schedules, because the $\lambda$-return always looks ahead over the 8-step rollout. The only thing that changes is *when* the network is updated and on *how much* data. At small $N$, this means a transition can wait up to 128 steps before it is used, and we log this delay.

**Streaming components inside PQN (ablation).** Each component can be turned on separately in our PQN implementation. *Watkins returns* (`--returns watkins`) replace $\lambda$ with $\lambda \cdot \mathbb{1}[a_{t+1} = \arg\max_a Q(s_{t+1}, a)]$, which cuts the return after an exploratory action, as Stream Q($\lambda$) does. *Backward-view traces* (`--traces`) replace the forward-view returns with online updates after every step, using an accumulating trace per environment, $z \leftarrow \gamma \lambda \mathbb{1}[a \text{ greedy}] z + \nabla_w Q(s,a;w)$, and the update direction $\delta z$ [@sutton2018rl]. Comparing PQN with Watkins returns isolates the effect of cutting the trace. Comparing Watkins returns with traces isolates the forward view against the backward view. Sparse initialization, ObGD and normalization follow Elsayed et al. [@elsayed2024streaming] (see Background). With `--obgd`, ObGD fully replaces Adam and gradient clipping. Since it is not clear what base step size suits a batched update, we try both PQN's Adam step size ($2.5 \times 10^{-4}$) and Stream Q($\lambda$)'s ($\alpha = 1.0$).

# Experimental Setup

<!-- OWNER: Simantini. Environments, budgets, seeds, statistics, and how each hyperparameter was chosen -->
Each full run has a budget of five million environment transitions and uses one of five seeds (0 to 4). PQN finishes its current eight-step rollout when the budget runs out, which adds 192 extra transitions at $N=32$ and $N=128$. The agent comparison, the environment sweep and the component experiments all cover Breakout, Asterix, Freeway and Seaquest. For Space Invaders, we only ran the random-policy baseline.

The learning agents use the shared network and exploration schedule from Methods. Every 100,000 training transitions, we evaluate for 10 episodes with $\epsilon=0.01$ on separate environment seeds. The final training return is the episode-weighted average over the last 5% of recorded transitions. For each game, we summarize scores across seeds with the interquartile mean (IQM) and 95% percentile-bootstrap intervals [@agarwal2021precipice]. A non-finite value marks a run as numerically diverged. In the sweep, we also count low-scoring runs, whose final return is below half of the same game's controlled $N=128$ IQM.

The Breakout and Asterix DQN baselines, the PQN environment sweep and the first component tests ran on an Apple M4 laptop. The Breakout and Asterix Stream Q($\lambda$) runs and the remaining first-round component tests ran on the Grace cluster, with up to 16 single-threaded runs at once. All Freeway and Seaquest learning agents ran on Grace with up to 32 single-threaded runs at once. Scores are compared at the same transition budget. Because runtime, memory and throughput depend on the machine and how busy it is, the cost table reports timings per game.

| Parameter | Agent | Value | How chosen |
|---|---|---|---|
| $\gamma$ | all | 0.99 | Standard value; not tuned |
| Exploration $\epsilon$ | Learning agents | 1.0 to 0.01 over the first 5% of training | Set once and shared by all agents; not tuned |
| $\lambda$ | PQN | 0.65 | Taken from [@gallici2025pqn]; not tuned |
| Adam step size | PQN | $2.5 \times 10^{-4}$ | Sweep over $\{1, 2.5, 5\} \times 10^{-4}$, 5 seeds each (15 runs), Breakout at $N=128$ |
| RMSProp step size | DQN | $2.5 \times 10^{-4}$ | Taken from [@young2019minatar]; not tuned |
| $\lambda$, $\alpha$, $\kappa$ | Stream Q($\lambda$) | 0.8, 1.0, 2 | MinAtar settings in Elsayed et al. [@elsayed2024streaming]; not tuned |
| $\alpha$, $\kappa$ | PQN with ObGD | $2.5 \times 10^{-4}$ (all four games), $1.0$ (Breakout and Asterix), $\kappa=2$ | Two values tried: PQN's and Stream Q's base step sizes, with Stream Q's $\kappa$ |

# Results

## Effect of the Number of Parallel Environments

<!-- OWNER: Nikitha. Env sweep, divergence/collapse, cost -->
![Final return of PQN as a function of the number of parallel environments $N$ (IQM over 5 seeds, 95% bootstrap CIs). Dashed: DQN; dotted: random policy.](figures/env_sweep.png){width=100%}

**With the update schedule fixed, PQN learns at $N=1$ on Breakout and Asterix.** Under controlled batching, going from $N=128$ to $N=1$ barely changes Asterix: the IQM is 45.2 [40.0, 49.3] at $N=1$ and 47.3 [44.3, 50.5] at $N=128$. On Breakout, the return drops by about 20%, from 21.6 [20.0, 23.6] to 17.7 [15.7, 20.7], and the intervals for $N=1$, 2 and 8 overlap. None of the 100 sweep runs on Breakout and Asterix produced a non-finite loss or parameter, at any $N$ and in either schedule. On Asterix, PQN beats DQN by a wide margin at every $N$ (DQN: 17.0 [16.8, 18.1]). On Breakout, DQN (23.6 [20.8, 26.1]) is a little ahead of controlled PQN.

![The same runs plotted against the number of gradient updates. Under native batching, Breakout return rises with the number of updates; the controlled runs (all at 39k updates) lie on the same trend.](figures/env_sweep_updates.png){width=100%}

**Under native batching, $N$ is mixed up with the number of updates.** With native batching, the Breakout trend flips: $N=1$ scores 37.1 [23.7, 48.4], while $N=128$ scores only 8.1 [6.8, 9.6], below half of the controlled $N=128$ return in all five seeds. When we plot the same runs against the number of updates, the native runs fall on a single rising curve, and the controlled runs, which all make 39k updates, sit on that same curve. With a 5M-transition budget, native $N=128$ makes only 4,883 updates. So its low score comes from too few updates, not from too many environments. On Asterix, the return changes little with either $N$ or the number of updates.

The other 100 sweep runs, on Freeway and Seaquest, also finished without numerical divergence. On Freeway, controlled PQN reached a final training IQM of 62.0 at $N=1$ but stayed close to zero at $N=128$. Native batching at $N=128$ also gave a point estimate near zero. Because the controlled $N=128$ reference is close to zero, the relative collapse threshold tells us nothing on Freeway. On Seaquest, one of the five controlled $N=1$ seeds fell below the collapse threshold, and the IQM was 44.6 [17.3, 50.5] at $N=1$ and 51.8 [27.1, 74.1] at $N=128$.

Table: Final return of every PQN configuration in the sweep, with DQN and random for reference. "Collapsed" counts seeds below half of the controlled $N=128$ IQM on the same game.

<!-- TABLE: env_sweep -->

**Cost.** The cost table below averages over Breakout and Asterix. PQN finishes a 5M-transition run in 0.1 to 1.1 hours on one CPU core, while DQN needs 13.7 hours. DQN makes one update per transition, and each update samples from its 100k-transition buffer. Peak memory is similar across agents (330 to 490 MB). MinAtar's binary observations keep the buffer small, so most of the memory goes to Python and PyTorch.

| Config | Updates | Transitions/s | Wall-clock (h) | Peak memory (MB) |
|---|---|---|---|---|
| PQN $N=1$ controlled | 39,062 | 2,272 | 0.6 | 334 |
| PQN $N=128$ controlled | 39,064 | 8,015 | 0.2 | 450 |
| PQN $N=1$ native | 625,000 | 1,283 | 1.1 | 346 |
| PQN $N=128$ native | 4,883 | 12,748 | 0.1 | 493 |
| PQN $N=1$ + backward-view traces | 5,000,000 | 263 | 5.3 | 371 |
| DQN | 4,995,001 | 102 | 13.7 | 370 |
| Stream Q($\lambda$)$^\dagger$ | 5,000,000 | 434 | 3.2 | 431 |

: Cost per 5M-transition run, one CPU thread per run, averaged over Breakout and Asterix. Runs used 10 parallel jobs on an Apple M4 laptop, except $^\dagger$, which ran on the Grace cluster, so its wall-clock time is not directly comparable. Agents that update after every transition (DQN, traces, Stream Q) process transitions 5-22$\times$ more slowly than PQN at $N=1$, and up to 78$\times$ more slowly than PQN at $N=128$. Full table: `analysis/tables/cost.md`.

## Comparison of Agents

<!-- OWNER: Simantini. Learning curves -->
![Evaluation return versus training transitions. Lines are IQM over completed seeds and ribbons show 95% bootstrap intervals.](figures/agent_comparison.png){width=100%}

All 20 Stream Q($\lambda$) runs finished without numerical divergence, and Stream Q($\lambda$) beat the random baseline on all four games. On Breakout, its final training IQM of 10.5 was below both controlled PQN with one environment (17.7) and DQN (23.6). On Asterix, its IQM of 14.4 was also below one-environment PQN (45.2), although its confidence interval overlaps with DQN's.

On Freeway, one-environment controlled PQN scored 62.0, DQN 59.9 and Stream Q($\lambda$) 56.1. On Seaquest, Stream Q($\lambda$) scored 22.3 and DQN 27.8, both below controlled PQN at $N=1$ and at $N=128$.

The evaluation curves use a separate stream of seeds, with learning switched off. Stream Q($\lambda$)'s final evaluation IQMs were 9.8 on Breakout, 11.4 on Asterix, 57.4 on Freeway and 24.2 on Seaquest. Each Stream Q($\lambda$) run made five million updates. On Grace, a run took 3.2 to 3.5 hours on average depending on the game, with mean peak memory between 430 and 441 MB. The PQN and DQN timings in the cost table above come from the laptop.

<!-- TABLE: agent_comparison -->

## Component Ablation

<!-- OWNER: Simantini -->
On Breakout, sparse initialization gave the highest final training IQM of all the variants, at both environment counts. Its point estimate rose from 17.7 to 24.3 at $N=1$ and from 16.7 to 22.5 at $N=2$, though the intervals across the five seeds are wide. On Asterix, sparse initialization lowered the point estimate, from 45.2 to 39.3 at $N=1$ and from 45.6 to 44.0 at $N=2$. Watkins returns stayed close to the base PQN scores on both games.

On Freeway, sparse initialization, traces, Watkins returns and normalization all stayed close to the base PQN scores at both environment counts. Seaquest showed bigger differences. Sparse initialization raised the final training IQM from 44.6 to 61.1 at $N=1$ and from 26.3 to 50.1 at $N=2$. Normalization also raised both Seaquest scores, to 59.6 and 47.4. On the other games, normalization gave mixed results on Breakout and lowered both scores on Asterix.

Eligibility traces stayed near the base PQN scores on Breakout and Freeway at $N=1$. On Asterix and Seaquest, they scored below the base configuration at both environment counts, and at $N=1$ on Seaquest the final training IQM fell to just 1.6. Note that the trace variants also change the update schedule: they make five million updates at $N=1$ and 2.5 million at $N=2$, compared with 39,062 for controlled PQN.

ObGD gave the lowest final training scores on all four games at both environment counts with the step size we first tested. It scored about 3.0 on Breakout, 0.5--0.6 on Asterix, 0.4--1.1 on Freeway and 0.4 on Seaquest. That first run reused the step size we had chosen for Adam. So on Breakout and Asterix, we reran it with Stream Q($\lambda$)'s base step size of $\alpha=1$, and the scores stayed at about the same level (3.1 on Breakout and 0.6 on Asterix at both environment counts). This makes sense, because the bound sets the effective step size whenever it is smaller than the base step size. All 200 original component runs and the 20 reruns finished without numerical divergence.

<!-- TABLE: ablation -->

# Discussion and Limitations

<!-- OWNER: Nikitha. Merits AND deficiencies -->
**Merits.** Controlling the update schedule lets us separate two things that PQN's native schedule mixes together: the number of environments, and the number and size of updates. Once these are separated, PQN without a replay buffer or a target network trained stably from a single environment in every run we did. In our experiments, more parallel environments made training faster but were not needed for numerical stability, and how they affected the return depended on the game. Freeway was the clearest case: there, a large $N$ actually hurt. All agents share the same network, exploration schedule, budget, evaluation protocol and statistics (IQM with bootstrap CIs over 5 seeds [@agarwal2021precipice]), so the differences we report come from the learning algorithms themselves.

**Limitations.**

- *Scale.* MinAtar's $10 \times 10$ observations and small network are a long way from full Atari. Instabilities that only show up with larger networks or longer horizons may not appear here.
- *Seeds and games.* The learning agents were compared on four of the five MinAtar games, and Space Invaders only has random-policy runs. With 5 seeds, some confidence intervals are wide (for example, Breakout native $N=1$: [23.7, 48.4]).
- *A single update budget.* The controlled schedule fixes 39k updates. A different budget could change how much a small $N$ costs. We also did not tune the learning rate per $N$; it was chosen at $N=128$.
- *Hyperparameters carried over.* DQN uses Young and Tian's settings [@young2019minatar], but with our shared LayerNorm network and exploration schedule instead of their originals, and $\lambda = 0.65$ comes from Atari [@gallici2025pqn]. We did not tune either on MinAtar.
- *The traces variant does not follow the batching control.* Backward-view traces update after every vector step, so they make more updates than the controlled schedule. Comparing traces with Watkins returns therefore mixes the effect of the view with the effect of update frequency.
- *Hardware and timing.* The laptop and Grace runs used different hardware and different numbers of jobs at once. The cost tables give timing and throughput for each machine separately.
- *Streaming components were tested one at a time.* Their effect on return varied with the game and the number of environments. ObGD's bound was derived for single-transition updates, so our batched version may not be the best way to generalize it, and it also gives up Adam's per-parameter step sizes. Stream Q($\lambda$) used the authors' MinAtar settings with our shared network, without retuning.

**Takeaway.** On all four games we tested, PQN with a single environment, LayerNorm and $\lambda$-returns reached higher final training scores than Stream Q($\lambda$). The benefit of each streaming component depended on the game, and the trace ablation also changed the update schedule.

# Conclusion

<!-- OWNER: Simantini -->
PQN learned from a single environment, without numerical divergence, on all four MinAtar games we studied. How much parallelism mattered depended on the game. The most striking case was Freeway, where controlled PQN scored 62.0 at $N=1$ but close to zero at $N=128$, even though both made the same number of updates. Stream Q($\lambda$) learned all four games with one update per transition, but its final scores stayed below single-environment PQN on each of them. The streaming components also helped on some games and not others. Sparse initialization and normalization raised both Seaquest scores, while ObGD, at the settings we tested, gave low returns everywhere. The trace comparisons also reflect a change in the update schedule, not only the traces themselves.

# Code Attribution {.unnumbered}

<!-- OWNER: Simantini -->
We implemented all agents and components ourselves in PyTorch. The README lists the references we consulted: DQN's MinAtar settings [@young2019minatar], PQN's Peng returns and LayerNorm [@gallici2025pqn], Watkins trace cutting [@sutton2018rl], and sparse initialization, normalization and ObGD [@elsayed2024streaming]. We also used CleanRL [@huang2022cleanrl] as a general reference implementation. The comparison and ablation tables use IQM with percentile-bootstrap intervals [@agarwal2021precipice].

# References {.unnumbered}

::: {#refs}
:::
