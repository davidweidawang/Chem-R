# Chem-R: Learning to Reason as a Chemist

### Overview
Chem-R is a general-purpose large model that achieves expert-level chemical reasoning via a three-stage training framework, outperforming existing language and chemistry foundation models on molecular- and reaction-level tasks. This repository contains the **Phase 3 (Multi-task GRPO)** code of Chem-R.

### Features
- **Efficient RL Training:** Built on the [EasyR1](https://github.com/hiyouga/EasyR1) framework, our training flow is optimized for rapid onboarding and straightforward extensibility.
- **Chemistry-Focused Multi-task Learning:** The core of this repository is its implementation of multi-task GRPO (Generative Relevance Policy Optimization), tailored specifically for a diverse set of chemistry tasks.

### Installation
First, set up the environment by following the instructions in the [EasyR1](https://github.com/hiyouga/EasyR1) repository. Then, install the additional dependencies required for this project:

```bash
pip install Levenshtein rouge-score nltk rdkit
```

### Quick Start

To begin training, navigate to the EasyR1 directory and execute the example script:

```bash
  cd Chem-R/EasyR1
  bash examples/llama3.1_8b_chem_multi_task_grpo.sh
```

### Datasets

Our multi-task training incorporates the following datasets across several categories:

| Task category | Datasets |
| --- | --- |
| Name Prediction | PubChem920k |
| Property Prediction | BACE, BBBP, ClinTox, HIV, Tox21 |
| Molecule Design                     | ChEBI-20                         |
| Molecule Captioning                 | ChEBI-20                         |
| Text-based Open Molecule Generation | TOMG-Bench                       |
| Yield prediction                    | Buchwald-Hartwig, Suzuki-Miyaura |
| Reagents selection                  | Suzuki-Miyaura                   |
| Reaction prediction                 | USPTO-Mixed                      |
| Retrosynthesis | USPTO-50k |

To support multi-task learning, we have extended the data format used in EasyR1 by adding a task field. This modification allows for task-specific identification and enables granular accuracy evaluation, facilitating detailed multi-task comparison and analysis.

### Acknowledgments
- This work is built upon the foundational  [EasyR1](https://github.com/hiyouga/EasyR1) project, which has been further developed and adapted for chemistry-specific applications.
- The design of our task-specific rewards was inspired by and partially adapted from the evaluation metrics established in [ChemLLMBench](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FChemFoundationModels%2FChemLLMBench) and [MolT5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fblender-nlp%2FMolT5).
