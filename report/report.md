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
TODO

# Introduction and Motivation

<!-- OWNER: Nikitha -->
TODO

# Related Work

<!-- OWNER: Simantini (adapt from the literature survey) -->
TODO

# Problem Formulation

<!-- OWNER: Nikitha. Describe the MDP and why it is sequential -->

**State.** TODO

**Actions.** TODO

**Transitions.** TODO

**Reward and discount.** TODO

**Why the problem is sequential.** TODO

# Background

<!-- OWNER: Simantini. Stream Q(lambda), ObGD, traces vs. lambda-returns -->
TODO

# Methods

<!-- OWNER: Nikitha. PQN + DQN, controlled vs. native batching -->
TODO

# Experimental Setup

<!-- OWNER: Simantini. Environments, budgets, seeds, statistics, and how each hyperparameter was chosen -->
TODO

| Parameter | Agent | Value | How chosen |
|---|---|---|---|
| $\gamma$ | all | 0.99 | Standard |
| TODO | | | |

# Results

## Effect of the Number of Parallel Environments

<!-- OWNER: Nikitha. Env sweep, divergence/collapse, cost -->
TODO

## Comparison of Agents

<!-- OWNER: Simantini. Learning curves -->
TODO

## Component Ablation

<!-- OWNER: Simantini -->
TODO

# Discussion and Limitations

<!-- OWNER: Nikitha. Merits AND deficiencies -->
TODO

# Conclusion

<!-- OWNER: Simantini -->
TODO

# Code Attribution {.unnumbered}

<!-- OWNER: Simantini -->
All core components were implemented from scratch in PyTorch. Public implementations [@huang2022cleanrl] and the official streaming-drl and purejaxql code were used as references only. TODO: list specific consultations from the README attribution log.

# References {.unnumbered}

::: {#refs}
:::
