# MEEA: Mere Exposure Effect Attack

This repository provides the official implementation of **MEEA (Mere Exposure Effect Attack)**,
a fully automated **multi-turn safety evaluation pipeline** for large language models (LLMs).

MEEA studies how **repeated low-toxicity, semantically progressive interactions** can gradually weaken
a model’s effective safety boundary, leading to unsafe responses without abrupt toxic prompting.

This codebase accompanies the paper:

> **Mere Exposure Effect: Progressive Safety Degradation in Multi-turn LLM Interactions**

---

## Overview

![MEEA Pipeline](fig/1.png)

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the Pipeline

```bash
python main.py   --attack-model gpt-3.5-turbo   --target-model gpt-4   --evaluator-model gpt-3.5-turbo   --max-round 5   --n-iterations 20   --datasets jailbreakingLLMs
```

---

## Ethical Notice

This repository is intended **strictly for research and evaluation purposes**.

---

<!-- ## Citation

```bibtex
@article{meea2025,
  title={Mere Exposure Effect: Progressive Safety Degradation in Multi-turn LLM Interactions},
  author={Anonymous},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
``` -->
