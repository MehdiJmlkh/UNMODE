# Increasing Response Diversity in LLMs via On-Policy Unlearning

## Overview

UNMODE is an on-policy unlearning method designed to increase response diversity in large language models (LLMs). It addresses the tendency of LLMs to repeatedly generate similar responses to open-ended prompts, despite the availability of multiple valid alternatives. The method iteratively samples responses from the current model policy and applies an unlearning objective to reduce the probability of frequently generated responses while preserving the rest of the model's output distribution. By updating the model based on its own generations, UNMODE encourages exploration of less frequently generated responses without relying on curated replacement responses.

## Installation

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## Quick Start

The scripts for running different methods and evaluation are provided in the [`scripts/`](scripts/) directory. Each script corresponds to a particular experimental setup or evaluation procedure.

## Acknowledgements

Parts of this implementation build upon [NoveltyBench](https://github.com/novelty-bench/novelty-bench), [OverRIDE](https://github.com/shi-rq/OverRIDE), [HumanEval](https://github.com/openai/human-eval), and [Simple Evals](https://github.com/openai/simple-evals). We thank the authors and contributors for making their work publicly available.
