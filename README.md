# LGVCS: LLM Surrogate-Assisted Multi-objective Optimization of Critical Vehicle Characteristic Settings for ADS Testing

This repository provides the official reproduction materials for **LGVCS** (LLM-Guided Vehicle Collision Scenario Generation). It includes the dataset, source code, and experimental results for preprocessing, fine-tuning, and inference.

## Table of Contents

- [Environment Dependencies](#1-environment-dependencies)
- [Directory Structure](#2-directory-structure)
- [How to Run](#3-how-to-run)
  - [Preprocessing / Prompt Dataset Generation](#31-preprocessing--prompt-dataset-generation)
  - [Fine-tuning](#32-fine-tuning)
  - [Evaluation / Inference](#33-evaluation--inference)
- [Model Weights](#4-model-weights)

## 1. Environment Dependencies

The project requires Python 3.8 or higher. Below are the key packages required to run the code (a full list is available in `Code/requirements.txt`):

- **Deep Learning Frameworks**: `torch==2.4.0`, `transformers==4.43.0`, `peft==0.12.0`, `accelerate==1.0.0`
- **Simulation & Optimization**: `carla==0.9.13`, `pymoo==0.6.1.2`
- **Data Processing**: `numpy==1.22.0`, `pandas==1.1.5`, `scipy==1.4.1`, `scikit-learn==1.2.2`
- **Hugging Face Ecosystem**: `huggingface_hub`, `datasets==2.14.0`, `safetensors==0.5.0`

### Installation

You can install the dependencies using pip:

```bash
pip install -r Code/requirements.txt
```

> **Note:** `Code/requirements.txt` was exported from the original environment and contains some local file paths (e.g., editable installs). If installation fails on those lines, please remove the `@ file://...` entries or reinstall the corresponding packages directly.

## 2. Directory Structure

The repository is organized as follows:

```text
LGVCS-main/
├── Code/                  # Source code (preprocessing, fine-tuning, evaluation)
├── Dataset/               # Generated prompt dataset and related data
├── Experimental Results/  # Experimental results and logs
└── README.md              # Project documentation
```

## 3. How to Run

### 3.1 Preprocessing / Prompt Dataset Generation

The pretraining code and raw files are provided in the `Code/` directory. Running the preprocessing script will directly generate the prompt dataset.

```bash
cd Code
python Dataset\DataProcessing\balanceData.py
python Dataset\SafetyDegree_Collision\LoraTrain\trainDataGenerate.py
```

> **Note:** Replace `<preprocess_script>.py` with the actual preprocessing entry point script located in the `Code/` directory.

### 3.2 Fine-tuning

To perform LoRA fine-tuning, run the provided shell script:

```bash
cd Code
bash finetune_lora_single_gpu.sh
```

### 3.3 Evaluation / Inference

To evaluate the model or run inference, execute the evaluation script:

```bash
cd Code
python evaluate_CrashWithModel4.py
```

## 4. Model Weights

**Coming Soon:** The model weights will be released on Hugging Face upon the acceptance of the paper. Please stay tuned!
