# Hate Speech and Misogyny Detection Research Project

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

This research project presents a comprehensive replication and contextual adaptation of the HEARTS framework for hate speech and misogyny detection in the German digital landscape. The project addresses the critical need for automated content moderation under Germany's Network Enforcement Act (NetzDG) through a Multi-Task Learning (MTL) architecture that simultaneously detects hate speech and misogyny while adhering to Green AI principles.

> ** Important:** **The detailed analysis with all exact results, methodology and comprehensive findings is available in the Jupyter notebook [`Detailed_Analysis_Hate_Speech_Misoygny_Detection.ipynb`](02_Context_Adaption_Germany/Detailed_Analysis_Hate_Speech_Misoygny_Detection.ipynb).**

### Key Contributions

- **Baseline Replication**: Successful replication of the HEARTS framework for stereotype detection using the Expanded Multi-Grain Stereotype Dataset (EMGSD)
- **German Context Adaptation**: Adaptation of the framework to German language with focus on hate speech and misogyny detection
- **Multi-Task Learning Architecture**: Development of a custom MTL model that reduces computational footprint by 50% compared to separate models
- **Green AI Compliance**: Utilization of DistilBERT to achieve high performance while minimizing carbon footprint
- **Statistical Validation**: Comprehensive evaluation comparing interventionist vs. robustness training approaches

---

## Project Structure

```
.
├── 01_Baseline_Replication/
│   └── HEARTS-Text-Stereotype-Detection/
│       ├── Exploratory Data Analysis/
│       ├── Model Training and Evaluation/
│       ├── Model Explainability/
│       └── LLM Bias Evaluation Exercise/
│
├── 02_Context_Adaption_Germany/
│   ├── Model Training Scripts (trial_1, trial_2)
│   ├── Evaluation Scripts
│   ├── Preprocessing Pipeline
│   ├── Model Architecture (Custom MTL)
│   └── Evaluation Results/
│
└── 03_Evaluation_Results/
    ├── evaluation_results_trial_1/
    ├── evaluation_results_trial_2/
    └── Statistical Analysis/
```

---

## 01_Baseline_Replication

This section contains the replication of the original HEARTS framework for stereotype detection. For detailed documentation, see the [README](01_Baseline_Replication/HEARTS-Text-Stereotype-Detection/README.md) in this directory.

### Features

- **Exploratory Data Analysis**: Analysis of group distributions, text length, and sentiment/regard trends in EMGSD
- **Model Training & Evaluation**: Training and evaluation of BERT, ALBERT-V2, DistilBERT, and logistic regression models
- **Model Explainability**: SHAP and LIME explanations for model interpretability
- **LLM Bias Evaluation**: Classification and evaluation of bias in various LLM outputs (GPT-4, Claude, Gemini, Llama, Mistral)

### Quick Start

```bash
cd 01_Baseline_Replication/HEARTS-Text-Stereotype-Detection
pip install -r requirements.txt
```

---

## 02_Context_Adaption_Germany

This section contains the German context adaptation focusing on hate speech and misogyny detection using Multi-Task Learning.

### Key Adaptations

1. **Architecture**: Custom `DistilBertForMultitask` class replacing standard single-task classification
2. **Backbone Model**: `distilbert-base-german-cased` for German language-specific processing
3. **Multi-Task Learning**: Shared encoder with two specialized output heads:
   - **Head A**: Socio-political hate and xenophobia detection
   - **Head B**: Misogyny detection (exclusively from GMHP7k subset)
4. **Context Window**: Reduced to 128 tokens (from 512) for efficiency
5. **Loss Function**: Custom weighted `BCEWithLogitsLoss` with masking for heterogeneous datasets

### Training Trials

#### Trial 1: Interventionist Approach
- Class weighting (~14.17) to address 1:140 class imbalance
- Early stopping for sensitivity optimization
- Targets high recall for minority class

#### Trial 2: Robustness Baseline
- Standard unweighted loss
- Tests pre-trained model robustness without manual intervention
- Evaluates architectural stability

### Usage

#### Training

```bash
cd 02_Context_Adaption_Germany

# Trial 1: Interventionist approach
python train_mtl_trial_1.py

# Trial 2: Robustness baseline
python train_mtl_trial_2.py
```

#### Evaluation

```bash
# Evaluate Trial 1
python evaluate_trial_1.py

# Evaluate Trial 2
python evaluate_trial_2.py

# Compare both trials
python compare_trials.py
```

#### Prediction

```bash
python predict.py --input_file <your_input_file.csv>
```

### Data Requirements

- German hate speech dataset (de_hf_112024.csv)
- GMHP7k corpus for misogyny annotations
- Preprocessed training/test splits (train_processed.csv, test_processed.csv)

---

## 03_Evaluation_Results

This section contains comprehensive evaluation results from both training trials, including:

- **Confusion Matrices**: For both hate speech and misogyny detection
- **Performance Metrics**: F1-scores, precision, recall with confidence intervals
- **Learning Curves**: Training and validation performance over epochs
- **Precision-Recall Curves**: For both tasks
- **Class Distributions**: Visualization of dataset characteristics
- **Statistical Analysis**: McNemar and Wilcoxon tests comparing trials

### Key Findings

- Both trials achieve competitive performance on hate speech detection
- Statistical validation confirms architectural convergence reliability
- MTL architecture successfully reduces computational footprint while maintaining performance
- Results validate the framework's applicability to German language and NetzDG compliance requirements

---

## Setup and Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- 16GB+ RAM (recommended)

### Installation

1. Clone this repository:
```bash
git clone https://github.com/sahil-ejaz/Hate-Speech-Misogyny-Detection-Research-Project.git
cd Hate-Speech-Misogyny-Detection-Research-Project
```

2. Install dependencies for baseline replication:
```bash
cd 01_Baseline_Replication/HEARTS-Text-Stereotype-Detection
pip install -r requirements.txt
```

3. Install dependencies for German adaptation:
```bash
cd ../../02_Context_Adaption_Germany
pip install torch transformers datasets scikit-learn pandas numpy matplotlib seaborn
```

### Environment Setup

For the German adaptation, ensure you have:
- PyTorch (with CUDA if available)
- Transformers library
- German DistilBERT model will be downloaded automatically

---

## Methodology

### Baseline Replication

The baseline replication follows the original HEARTS methodology:
- Fine-tuning transformer models on EMGSD
- Ablation studies on core datasets (MGSD, Augmented WinoQueer, Augmented SeeGULL)
- Explainability analysis using SHAP and LIME
- LLM bias evaluation across multiple models

### German Context Adaptation

The adaptation employs:
- **Multi-Task Learning**: Simultaneous learning of hate speech and misogyny detection
- **Label Harmonization**: Strategic decoupling of misogyny from general hate speech
- **Green AI Principles**: DistilBERT for efficiency, reduced context window
- **Statistical Rigor**: Comparative trials with statistical validation

---

## Results Summary

### Baseline Replication
- Successfully replicated HEARTS framework metrics
- Validated explainability methods
- Comprehensive LLM bias evaluation completed

### German Adaptation
- **Trial 1 (Interventionist)**: Optimized for sensitivity with class weighting
- **Trial 2 (Robustness)**: Baseline performance without manual intervention
- Both trials demonstrate competitive performance
- Statistical tests confirm model reliability

Detailed results are available in `03_Evaluation_Results/`.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{hearts-german-adaptation2024,
  title={Hate Speech and Misogyny Detection: Replication and German Context Adaptation of the HEARTS Framework},
  author={Ejaz, Sahil},
  year={2024},
  howpublished={\url{https://github.com/sahil-ejaz/Hate-Speech-Misogyny-Detection-Research-Project}}
}
```

For the original HEARTS framework, please cite:
```bibtex
@article{hearts2024,
  title={HEARTS: Enhancing Stereotype Detection with Explainable, Low-Carbon Models},
  journal={arXiv preprint arXiv:2409.11579},
  year={2024}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](01_Baseline_Replication/HEARTS-Text-Stereotype-Detection/LICENSE) file for details.

---

## Author

**Sahil Ejaz**
- MSc AI candidate
- Interested in Responsible AI, Robotics, RL & Computer Vision
- GitHub: [@sahil-ejaz](https://github.com/sahil-ejaz)

---

## Acknowledgments

- Original HEARTS framework authors
- Holistic AI for the baseline implementation
- Hugging Face for transformer models and infrastructure
- German hate speech dataset contributors

---

## Contact

For questions, collaborations, or feedback, please open an issue on this repository.

