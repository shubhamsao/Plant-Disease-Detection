# 🌿 AI-Powered Plant Disease Detection and Treatment Recommendation

A deep learning system that detects plant diseases from leaf images and generates farmer-friendly treatment recommendations using Generative AI.

## Project Overview

Plant diseases significantly reduce agricultural productivity worldwide. This project builds an end-to-end AI system that:
- Detects plant diseases from leaf images (Apple, Potato, Tomato — 17 classes)
- Classifies the disease type with a confidence score
- Generates treatment recommendations using a Hugging Face LLM
- Provides farmers with actionable insights through a simple web application

## Dataset

- **Source:** [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) — Kaggle
- **Scope:** 3 crops (Apple, Potato, Tomato), 17 disease/healthy classes
- **Training images:** 31,818 | **Validation images:** 7,954
- Verified class balance (~1,700–2,000 images per class) and zero corrupt files

## Models Trained & Compared

| Model | Trainable Params | Validation Accuracy |
|---|---|---|
| Baseline CNN (from scratch) | 22.2M | 94.22% |
| **EfficientNetB0 (transfer learning)** | 332K | **96.29%** ✅ (selected) |
| MobileNetV2 (transfer learning) | 332K | 92.72% |

EfficientNetB0 was selected as the final model for deployment based on highest validation accuracy and F1-scores across classes.

## Generative AI Integration

Treatment recommendations are generated using Hugging Face LLMs:
- **Qwen2.5-7B-Instruct** (primary, used in the deployed app)
- **Llama-3.1-8B-Instruct** (compared qualitatively)

## Tech Stack

- **Deep Learning:** TensorFlow / Keras, EfficientNetB0, MobileNetV2
- **Generative AI:** Hugging Face Inference API
- **Deployment:** Streamlit
- **Other:** Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/Plant-Disease-Detection.git
cd Plant-Disease-Detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

You'll need a free [Hugging Face API token](https://huggingface.co/settings/tokens) — add it to `.streamlit/secrets.toml`:
```toml
HF_TOKEN = "your_token_here"
```

## Project Structure
Plant-Disease-Detection/
├── app.py
├── requirements.txt
├── models/
│   └── efficientnet_best.h5
├── data/
│   └── llm_recommendations.json
└── notebooks/
└── (training & evaluation notebook)

## Results & Evaluation

Full evaluation including precision, recall, F1-score, and confusion matrices for all three models is documented in the project report.

## Author
https://github.com/shubhamsao
Built as part of a Data Science capstone project (GUVI / IIT Madras program).