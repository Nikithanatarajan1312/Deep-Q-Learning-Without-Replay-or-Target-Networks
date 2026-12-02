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

**Video:** TODO (unlisted YouTube URL)  
**Code:** <https://github.com/Nikithanatarajan1312/Deep-Q-Learning-Without-Replay-or-Target-Networks>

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
Deep Q-learning is usually stabilised by two components that cost memory and delay learning: a replay buffer and a target network. Two recent lines of work drop both. Streaming Q($\lambda$) [@elsayed2024streaming] learns from one transition at a time using eligibility traces, an overshooting-bounded step size (ObGD), sparse initialisation and observation/reward normalisation. PQN [@gallici2025pqn] instead relies on LayerNorm, $\lambda$-returns over short rollouts, and many parallel environments, which it argues decorrelate the data in place of a buffer. We test where the second approach stops working by sweeping PQN's number of parallel environments $N$ from 128 down to 1 on MinAtar [@young2019minatar] under a fixed budget of 5M transitions, and by controlling the number and size of gradient updates so that $N$ is not confounded with how often the network is updated. We compare against DQN [@mnih2015dqn] and Streaming Q($\lambda$), and ablate streaming components inside PQN at low $N$. On Breakout and Asterix, with 5 seeds per configuration, no PQN run diverged and PQN did not collapse at $N=1$ when the update schedule was held fixed: on Asterix it matched its $N=128$ return (45.2 vs. 47.3) and reached roughly 2.7$\times$ DQN's return, while on Breakout it lost about 20% (17.7 vs. 21.6). Under PQN's native batching, the apparent effect of $N$ on Breakout is explained by the number of gradient updates, which varies 128-fold across $N$. Streaming Q($\lambda$) also learned stably from one environment but finished below PQN at $N=1$ on both games (10.5 vs. 17.7 on Breakout, 14.4 vs. 45.2 on Asterix). Among the streaming components added to PQN, none helped on both games: sparse initialisation raised the Breakout return at $N=1$ (24.3 vs. 17.7) but not the Asterix return, and ObGD prevented learning at both base step sizes we tried.

# Introduction and Motivation

<!-- OWNER: Nikitha -->
Deep Q-Network (DQN) [@mnih2015dqn] made value-based deep reinforcement learning work by adding two stabilisers to Q-learning: a *replay buffer* that stores past transitions and samples them uniformly, and a *target network*, a periodically copied set of weights used to compute bootstrap targets. Both address the "deadly triad" of function approximation, bootstrapping and off-policy learning [@sutton2018rl]. Both also have costs. The buffer holds 100k transitions in memory and makes every update use stale data; the target network delays the propagation of new value estimates by thousands of updates. Neither is available to an agent that must learn on a small device, or online from a single stream of experience.

Two recent methods remove both stabilisers, but in opposite directions. **Streaming Q($\lambda$)** [@elsayed2024streaming] updates after every single transition, with batch size one, and compensates with eligibility traces, ObGD (a step size bounded to prevent overshooting), sparse initialisation and running normalisation of observations and rewards. **PQN** [@gallici2025pqn] keeps mini-batch updates but takes them from many parallel environments, adds LayerNorm to the network, and regresses onto Peng's Q($\lambda$) returns computed over short rollouts with the live network. Gallici et al. argue that LayerNorm makes the target network unnecessary and that parallel environments decorrelate the data in place of a buffer.

The second claim leaves an open question that matters in practice: *how many parallel environments are enough?* Many settings, such as a single robot or an embedded controller, have exactly one environment. If PQN still works at $N=1$, its parallelism is a speed-up rather than a requirement, and its recipe could be used where streaming methods are used today. If it fails, the streaming components may be exactly what is missing. Answering this needs care, because in PQN's own schedule, changing $N$ also changes how many gradient updates are taken and how large each batch is.

**Contributions.** (1) A sweep of PQN over $N \in \{128, 32, 8, 2, 1\}$ on MinAtar under a fixed 5M-transition budget, run in two conditions: PQN's *native* batching, and a *controlled* schedule that fixes the number and size of updates across $N$. (2) A comparison against DQN and Streaming Q($\lambda$) under the same network, exploration schedule and budget, including wall-clock time and memory. (3) An ablation that adds streaming components (Watkins-style trace cutting, backward-view traces, ObGD, sparse initialisation, normalisation) to PQN at low $N$.

# Related Work

<!-- OWNER: Simantini (adapt from the literature survey) -->
DQN uses experience replay to train on sampled past transitions and a periodically refreshed target network to stabilize bootstrapping [@mnih2015dqn]. Target networks have been studied as a way to improve the stability of temporal-difference updates [@fellows2023target]. MinAtar provides a small, reproducible benchmark for examining such design choices [@young2019minatar].

PQN collects fresh samples across parallel environments and uses LayerNorm, with no replay buffer or target network [@gallici2025pqn]. It builds learning targets from short rollouts using Peng's Q($\lambda$) [@kozuno2021peng]. Stream Q($\lambda$) takes an online approach with a single transition per update. It uses Watkins eligibility traces, sparse initialization, data scaling, and an adaptive cap on each update [@elsayed2024streaming; @sutton2018rl]. Our experiment tests how much the number of parallel environments matters for PQN when its update count and batch size are held approximately fixed, and evaluates which streaming components transfer to low-parallelism PQN.

# Problem Formulation

<!-- OWNER: Nikitha. Describe the MDP and why it is sequential -->

MinAtar [@young2019minatar] has five games: Asterix, Breakout, Freeway, Seaquest and Space Invaders. We compare learning agents on Breakout and Asterix, and run the random baseline on all five. MinAtar keeps the core dynamics of the Atari 2600 games on a $10 \times 10$ grid, so experiments are cheap enough for multi-seed sweeps on a CPU. Each game is an episodic MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$.

**State.** An observation $s_t \in \{0,1\}^{10 \times 10 \times C}$, with one binary channel per object type, e.g. paddle, ball, trail and brick in Breakout ($C=4$), or player, enemy, gold and trail in Asterix ($C=4$). $C$ ranges from 4 to 10 across games. The "trail" channels encode the previous position of moving objects, so a single frame is close to Markov and we do not stack frames.

**Actions.** We use MinAtar's full action set $\mathcal{A} = \{$no-op, left, up, right, down, fire$\}$, $|\mathcal{A}| = 6$, for every game. Actions outside a game's minimal set act as no-ops.

**Transitions.** Dynamics are stochastic. Enemy and object spawns are random, and we use *sticky actions* with probability 0.1: with that probability the environment repeats the previous action instead of the chosen one [@young2019minatar]. Episodes end when the agent loses (e.g. misses the ball in Breakout, or is hit in Asterix) or, in Freeway, after a fixed time limit. We auto-reset environments, so each parallel environment produces an unbroken stream of episodes.

**Reward and discount.** Rewards are sparse and game-defined: +1 per brick in Breakout and per piece of gold collected in Asterix, for example. We do not clip or shape them. The discount is $\gamma = 0.99$. The agent maximises the expected discounted return $\mathbb{E}\left[\sum_{k \ge 0} \gamma^k r_{t+k+1}\right]$, and we report undiscounted episode returns.

**Why the problem is sequential.** Actions have delayed consequences. In Breakout, a paddle movement determines many steps later whether the ball is returned; in Asterix, moving into a lane determines whether gold or an enemy arrives there next. Rewards therefore cannot be attributed to the current action alone, and the agent must estimate long-horizon action values $Q^\ast(s,a)$ by bootstrapping. Bootstrapping with function approximation off-policy is precisely the setting where replay buffers and target networks are usually needed for stability, which is what this project tests.

# Background

<!-- OWNER: Simantini. Stream Q(lambda), ObGD, traces vs. lambda-returns -->
A Q-network predicts the discounted future reward associated with each action. Stream Q($\lambda$) takes one game step and computes a temporal-difference error $\delta_t$ from the scaled reward, the live network's best next-action value, and its value for the action taken. The next-action value contributes zero on a terminal transition. The agent keeps an eligibility trace $z_t$ of recent action-value gradients, decaying the older contributions by $\gamma\lambda$. A non-greedy action clears the old trace before its own gradient is added, and the end of an episode clears the trace after the final update. This lets a new reward update weights associated with earlier actions in the same episode. PQN's forward-view $\lambda$-returns use rewards already present in an eight-step rollout to construct a target for each observation [@sutton2018rl; @elsayed2024streaming; @gallici2025pqn].

Overshooting-bounded gradient descent (ObGD) updates the weights in the direction $\delta_t z_t$ with effective step size $\min(\alpha,1/[\kappa\max(|\delta_t|,1)\lVert z_t\rVert_1])$. A zero trace produces a zero weight change. We use sparse initialization and running observation statistics. The reward scale is the running standard deviation of a discounted reward sum tracked separately for each environment, with the sum reset after each terminal step. Evaluation applies the frozen observation statistics and measures raw game rewards [@elsayed2024streaming].

The PQN ablation replaces Adam and gradient clipping with a minibatch adaptation of ObGD. We factor the mean absolute TD error out of the negative mean loss gradient to define a batch trace, then apply the single-transition cap using that mean absolute error. The backward-view PQN arm uses its existing mean trace-weighted update direction in the same calculation. Both cases recover the single-transition rule at batch size one.

# Methods

<!-- OWNER: Nikitha. PQN + DQN, controlled vs. native batching -->
All agents share one Q-network: a $3 \times 3$ convolution with 16 channels, a 128-unit fully connected layer, and a linear head over the 6 actions, with LayerNorm before each ReLU. All agents use $\epsilon$-greedy exploration with $\epsilon$ decaying linearly from 1.0 to 0.01 over the first 5% of the 5M-transition budget, so exploration is identical for every agent and every $N$.

**DQN** [@mnih2015dqn]. We use the MinAtar settings of @young2019minatar: a replay buffer of the last 100k transitions, uniform minibatches of 32, one update per environment step after 5k warm-up transitions, a target network copied every 1,000 updates, the Huber loss, and centred RMSProp (step size $2.5 \times 10^{-4}$, $\alpha = 0.95$, $\epsilon = 0.01$). The TD target is $y = r + \gamma (1-d) \max_{a'} Q(s', a'; w^-)$, where $w^-$ are the target-network weights.

**PQN** [@gallici2025pqn]. PQN collects a rollout of $T=8$ steps from each of $N$ parallel environments. It then computes Peng's Q($\lambda$) returns backwards through the rollout with the *current* network, so there is no target network:
$$G_t = r_{t+1} + \gamma (1 - d_{t+1}) \left[\lambda G_{t+1} + (1-\lambda) \max_{a'} Q(s_{t+1}, a'; w)\right], \qquad G_T = \max_{a'} Q(s_T, a'; w),$$
with $\lambda = 0.65$. It regresses $Q(s_t, a_t; w)$ onto these fixed targets with the loss $\tfrac{1}{2}(G_t - Q(s_t,a_t;w))^2$, using Adam (step size $2.5 \times 10^{-4}$, chosen by a sweep) and gradient-norm clipping at 10. Data are used once and discarded, so there is no replay buffer.

**Controlled vs. native batching.** In PQN's *native* schedule, each rollout of $8N$ transitions produces one gradient update on a batch of size $8N$. Changing $N$ under a fixed transition budget therefore changes two things at once: the number of updates (625,000 at $N=1$, 4,883 at $N=128$) and the batch size (8 vs. 1,024). We add a *controlled* schedule that fixes both. There is one update per 128 transitions, always on a minibatch of 128, giving 39,062 updates for every $N$. For $N \ge 16$, each rollout is shuffled and split into $8N/128$ minibatches. For $N < 16$, consecutive rollouts are accumulated until 128 transitions are available. The targets are identical in both schedules because the $\lambda$-return horizon is always the 8-step rollout; only *when* and on *how much* data the network is updated changes. Accumulating rollouts at small $N$ means a transition waits up to 128 steps before it is used, and we log this delay.

**Streaming components inside PQN (ablation).** Each component can be switched on independently in our PQN implementation. *Watkins returns* (`--returns watkins`) replace $\lambda$ by $\lambda \cdot \mathbb{1}[a_{t+1} = \arg\max_a Q(s_{t+1}, a)]$, cutting the return after an exploratory action as Streaming Q($\lambda$) does. *Backward-view traces* (`--traces`) replace the forward-view returns by online updates after every step with a per-environment accumulating trace $z \leftarrow \gamma \lambda \mathbb{1}[a \text{ greedy}] z + \nabla_w Q(s,a;w)$ and the update direction $\delta z$ [@sutton2018rl]. Comparing PQN with Watkins returns isolates the trace cut; comparing Watkins returns with traces isolates the forward vs. backward view. Sparse initialisation, ObGD and normalisation follow @elsayed2024streaming (see Background). With `--obgd`, ObGD replaces Adam and gradient clipping entirely; because the right base step size for a batched update is unclear, we test both PQN's Adam step size ($2.5 \times 10^{-4}$) and Stream Q($\lambda$)'s ($\alpha = 1.0$).

# Experimental Setup

<!-- OWNER: Simantini. Environments, budgets, seeds, statistics, and how each hyperparameter was chosen -->
Each full run has a target budget of five million environment transitions and uses one of five seeds (0 through 4). PQN finishes the current eight-step rollout at the end of its budget, which adds 192 transitions at $N=32$ and $N=128$. The agent comparison and component experiments cover Breakout and Asterix. Random-policy runs also cover Freeway, Seaquest, and Space Invaders. The comparison tables use the full-budget score files available when the report is built.

Learning agents use the shared network and exploration schedule described in Methods. Every 100,000 training transitions, we evaluate for 10 episodes with $\epsilon=0.01$ and separate environment seeds. Final training return is the episode-weighted average over the last 5% of recorded transitions. We summarize scores per game using the interquartile mean (IQM) and 95% percentile-bootstrap intervals across seeds [@agarwal2021precipice]. Non-finite values flag numerical divergence. The sweep also counts low-scoring runs whose final return falls below half the same game's controlled $N=128$ IQM.

The DQN baselines, PQN environment sweep, and initial component tests ran on an Apple M4 laptop. The Stream Q($\lambda$) runs and remaining component tests ran on the Grace cluster with up to 16 single-threaded runs in parallel. Score comparisons use a shared transition budget. Runtime, memory, and throughput depend on the machine and the training load.

| Parameter | Agent | Value | How chosen |
|---|---|---|---|
| $\gamma$ | all | 0.99 | Standard |
| Exploration $\epsilon$ | Learning agents | 1.0 to 0.01 over the first 5% of training | Shared schedule |
| $\lambda$ | PQN | 0.65 | @gallici2025pqn |
| Adam step size | PQN | $2.5 \times 10^{-4}$ | Breakout sweep at $N=128$ |
| RMSProp step size | DQN | $2.5 \times 10^{-4}$ | @young2019minatar |
| $\lambda$, $\alpha$, $\kappa$ | Stream Q($\lambda$) | 0.8, 1.0, 2 | MinAtar settings in @elsayed2024streaming |
| $\alpha$, $\kappa$ | PQN with ObGD | $2.5 \times 10^{-4}$, 2 | PQN's base step size and the Stream Q cap multiplier |

# Results

## Effect of the Number of Parallel Environments

<!-- OWNER: Nikitha. Env sweep, divergence/collapse, cost -->
![Final return of PQN as a function of the number of parallel environments $N$ (IQM over 5 seeds, 95% bootstrap CIs). Dashed: DQN; dotted: random policy.](figures/env_sweep.png){width=100%}

**PQN does not collapse at low $N$ when the update schedule is held fixed.** Under controlled batching, reducing $N$ from 128 to 1 leaves Asterix essentially unchanged: an IQM of 45.2 [40.0, 49.3] at $N=1$ against 47.3 [44.3, 50.5] at $N=128$. On Breakout it lowers the return by about 20%, from 21.6 [20.0, 23.6] to 17.7 [15.7, 20.7], with overlapping intervals between $N=1$, 2 and 8. None of the 100 PQN runs diverged, i.e. produced a non-finite loss or parameter, at any $N$ in either schedule. On Asterix, PQN at every $N$ beats DQN by a wide margin (DQN: 17.0 [16.8, 18.1]). On Breakout, DQN (23.6 [20.8, 26.1]) is slightly above controlled PQN.

![The same runs plotted against the number of gradient updates. Under native batching, Breakout return rises with the number of updates; the controlled runs (all at 39k updates) lie on the same trend.](figures/env_sweep_updates.png){width=100%}

**Under native batching, $N$ is confounded with the number of updates.** Native batching reverses the trend on Breakout: $N=1$ scores 37.1 [23.7, 48.4] and $N=128$ only 8.1 [6.8, 9.6], which falls below half of the controlled $N=128$ return in all five seeds. Plotted against the number of updates, the native runs form a single increasing curve, and the controlled runs, which all take 39k updates, lie on it. With a 5M-transition budget, $N=128$ native takes only 4,883 updates. The low score therefore reflects too few updates, not too many environments. On Asterix, return varies little with either $N$ or the update count.

Table: Final return of every PQN configuration in the sweep, with DQN and random for reference. "Collapsed" counts seeds below half of the controlled $N=128$ IQM on the same game.

<!-- TABLE: env_sweep -->

**Cost.** Table 1 compares the cost of each configuration, averaged over games. PQN finishes a 5M-transition run in 0.1-1.1 hours on one CPU core, while DQN takes 13.7 hours. DQN performs one update per transition, and each update samples from the 100k-transition buffer. Peak memory is similar (330-490 MB): the binary MinAtar observations make the buffer small, and Python and PyTorch dominate the footprint.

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

Stream Q($\lambda$) completed all ten runs without numerical divergence. Its final training IQM was 10.5 [8.3, 12.6] on Breakout and 14.4 [11.2, 18.1] on Asterix, above the random baseline on both games. Controlled PQN with one environment scored higher on both games, reaching 17.7 on Breakout and 45.2 on Asterix. DQN reached 23.6 on Breakout and 17.0 on Asterix. The Asterix confidence intervals for DQN and Stream Q overlap.

The evaluation curves use a separate seed stream with learning disabled. The final evaluation scores for Stream Q were 9.8 on Breakout and 11.4 on Asterix. Each Stream Q run made five million updates. These runs averaged 3.2 hours and about 431 MB of peak resident memory on Grace. The PQN and DQN timings in the preceding section came from an Apple M4 laptop.

<!-- TABLE: agent_comparison -->

## Component Ablation

<!-- OWNER: Simantini -->
Sparse initialization has the highest final training IQM among the Breakout variants at both environment counts. The point estimate rises from 17.7 to 24.3 at $N=1$ and from 16.7 to 22.5 at $N=2$, with wide intervals across the five seeds. On Asterix, sparse initialization lowers the point estimate from 45.2 to 39.3 at $N=1$ and from 45.6 to 44.0 at $N=2$. Watkins returns stay close to the base PQN scores on both games.

Eligibility traces score 17.7 and 20.1 on Breakout, and 10.9 and 21.3 on Asterix at $N=1$ and $N=2$, respectively. The trace variants also change the update schedule, taking five million and 2.5 million updates at those environment counts versus 39,062 for controlled PQN. Observation and reward normalization produce mixed point estimates on Breakout and lower scores at both environment counts on Asterix.

ObGD gives the lowest final training scores across both games and environment counts at the tested step size. Scores are about 3.0 on Breakout and 0.5--0.6 on Asterix, where they are close to the random baseline. The ObGD ablation reused the step size chosen for Adam. A rerun with Stream Q($\lambda$)'s base step size $\alpha=1$ also stayed near these scores (3.1 on Breakout and 0.6 on Asterix at both environment counts), because ObGD's bound then sets the step size itself, so the step-size choice does not explain the failure. All 100 component runs finished without numerical divergence, including the low-scoring ObGD runs.

<!-- TABLE: ablation -->

# Discussion and Limitations

<!-- OWNER: Nikitha. Merits AND deficiencies -->
**Merits.** Controlling the update schedule separates two effects that PQN's native schedule mixes: the number of environments and the number and size of updates. With that separation, PQN without a replay buffer or a target network trained stably with a single environment in every run we made. Its parallelism therefore looks like a throughput benefit, not a stability requirement, at least on MinAtar. All agents share the network, exploration schedule, budget, evaluation protocol and statistics (IQM with bootstrap CIs over 5 seeds [@agarwal2021precipice]), so the differences we report come from the learning algorithms.

**Limitations.**

- *Scale.* MinAtar's $10 \times 10$ observations and small network are far from Atari. Instabilities that need larger networks or longer horizons may not appear here.
- *Seeds and games.* Learning agents were compared on only two of the five MinAtar games (Breakout and Asterix), so conclusions may not transfer to Freeway, Seaquest or Space Invaders. With 5 seeds, the CIs are wide in places (e.g. Breakout native $N=1$: [23.7, 48.4]).
- *A single update budget.* The controlled schedule fixes 39k updates. A different fixed budget could change how much low $N$ costs, and we did not tune the learning rate per $N$: it was chosen at $N=128$.
- *Hyperparameters carried across.* DQN uses @young2019minatar's settings with our shared LayerNorm network and exploration schedule rather than their original ones, and $\lambda = 0.65$ comes from Atari [@gallici2025pqn]. Neither was tuned on MinAtar.
- *The traces arm does not follow the batching control.* Backward-view traces update after every vector step, so they make more updates than the controlled schedule. Comparing traces with Watkins returns therefore mixes the view with the update frequency.
- *Single-machine timing.* Wall-clock numbers come from 10 concurrent single-threaded runs on one laptop, so they compare agents with each other but are not absolute speeds.

- *Streaming components were tested one at a time.* No single component helped on both games, so we did not run combinations. ObGD's bound was derived for single-transition updates; our batched adaptation may not be the best generalisation, and it also removes Adam's per-parameter step sizes. Stream Q($\lambda$) used the authors' MinAtar settings with our shared network, without retuning.

**Takeaway.** On MinAtar, PQN's parallel environments buy throughput, not stability. A single-environment PQN with LayerNorm and $\lambda$-returns outperformed Streaming Q($\lambda$) on both games we tested, and the streaming components did not transfer as a package: their benefits appear to depend on the per-transition update regime they were designed for.

# Conclusion

<!-- OWNER: Simantini -->
PQN learned from a single MinAtar environment on both Breakout and Asterix without numerical divergence in the controlled sweep. Low parallelism reduced final training return on Breakout, while Asterix scores were similar at $N=1$ and $N=128$. Stream Q also learned both games using one update per transition and finished with lower returns than controlled PQN at the same transition budget. Sparse initialization gave higher point estimates on Breakout and lower ones on Asterix. The effect of a component depended on the game, and the trace comparisons also depended on the update schedule.

# Code Attribution {.unnumbered}

<!-- OWNER: Simantini -->
The project implements the agents and components in PyTorch. The README records reference consultations for DQN's MinAtar settings [@young2019minatar], PQN's Peng returns and LayerNorm [@gallici2025pqn], Watkins trace cutting [@sutton2018rl], and sparse initialization, normalization, and ObGD [@elsayed2024streaming]. The comparison and ablation tables use IQM and percentile bootstrap intervals [@agarwal2021precipice].

# References {.unnumbered}

::: {#refs}
:::
