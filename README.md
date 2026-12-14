# neural-odes-to-sdes

![tests](https://github.com/krishypatel2007/neural-odes-to-sdes/actions/workflows/ci.yml/badge.svg)

A from-scratch replication of *Neural Ordinary Differential Equations*
(Chen et al., NeurIPS 2018, arXiv:1806.07366), extended with stochastic
dynamics (neural SDEs).

## Status
- [x] Milestone 0: setup
- [ ] Milestone 1: solvers from scratch
- [ ] Milestone 2: adjoint check
- [ ] Milestone 3: ODE-Net on MNIST
- [ ] Milestone 4: continuous normalizing flows
- [ ] Milestone 5: latent ODE on spirals
- [ ] Milestone 6: write-up

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt && pip install -e .
    pytest

## Results vs paper
(filled in as milestones complete)

## Differences from the paper
(every assumption and unresolved gap goes here)