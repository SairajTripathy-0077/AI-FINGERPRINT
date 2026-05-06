# 🔍 AI Model Fingerprinting

> **Can you identify which LLM wrote a piece of text — with no hints, no metadata, just the text itself?**

A machine learning project that builds a classifier to detect which Large Language Model authored a given piece of text — purely from writing style, with no metadata.

---

## 📌 Project Overview

Every Large Language Model has an invisible writing signature — shaped by its training data, alignment tuning, and RLHF process. GPT-4 hedges differently than Claude. Gemini structures arguments differently than LLaMA. These patterns are subtle, consistent, and machine-detectable.

This project:
- Constructs a custom dataset by querying 5 LLMs with identical prompts
- Engineers linguistic features capturing each model's writing style
- Trains and compares multiple classifiers
- Stress-tests the system with adversarial attacks (paraphrasing & style transfer)
- Visualizes results via an interactive Streamlit demo

| Detail | Value |
|--------|-------|
| **Track** | NLP / LLM |
| **Type** | Individual |
| **Timeline** | 1 Month |
| **Outcome** | CV + HuggingFace |

---

## 🧠 Why This Matters

AI authorship attribution is an emerging legal and forensic problem — touching academic integrity, misinformation detection, and AI safety. No clean off-the-shelf solution exists. This project sits at the boundary of active NLP research.

---

## 🗂️ Project Structure

```
ai-model-fingerprinting/
│
├── data/                        # Dataset and prompt bank
│   ├── prompts/                 # 200 prompts across 5 categories
│   └── responses/               # Collected LLM responses (1,000 samples)
│
├── features/                    # Feature extraction pipeline
│   ├── lexical.py               # Type-token ratio, hedge words, etc.
│   ├── syntactic.py             # spaCy-based sentence & clause analysis
│   └── semantic.py              # Embeddings, topic models, sentiment
│
├── models/                      # Trained classifiers
│   ├── classical/               # Random Forest, Gradient Boosting, SVM
│   └── distilbert/              # Fine-tuned DistilBERT (5-class)
│
├── adversarial/                 # Robustness testing
│   ├── paraphrase_attack.py
│   └── style_transfer_attack.py
│
├── interpretability/            # SHAP analysis
│   └── shap_analysis.py
│
├── app/                         # Streamlit demo
│   └── app.py
│
├── notebooks/                   # Experiment notebooks
├── reports/                     # Evaluation results & adversarial report
├── requirements.txt
└── README.md
```

---

## 🤖 Models Fingerprinted

| Model | Provider |
|-------|----------|
| GPT-4o | OpenAI |
| Claude 3.5 Sonnet | Anthropic |
| Gemini 1.5 Pro | Google |
| LLaMA 3.1 70B | Meta (via Groq) |
| Mistral Large | Mistral AI |

---

## 📊 Dataset

- **Size:** 1,000 labeled responses (200 prompts × 5 models)
- **Split:** 70% train / 15% val / 15% test (stratified by prompt category)
- **Prompt Categories:**

| Category | Prompts | Purpose |
|----------|---------|---------|
| Factual explanation | 40 | Tests knowledge presentation style |
| Opinion & argumentation | 40 | Tests hedging language and stance |
| Creative writing | 40 | Tests vocabulary and sentence rhythm |
| Code explanation | 40 | Tests technical language patterns |
| Emotional / empathetic response | 40 | Tests alignment-driven language |

Dataset published on 🤗 HuggingFace Datasets: *[Link coming soon]*

---

## 🔧 Features Engineered

### Lexical
- Type-Token Ratio (vocabulary diversity)
- Average word length & rare word frequency
- Hedge word rate (`perhaps`, `might`, `could`)
- Filler phrase rate (`certainly`, `great question`)
- Contraction usage, em-dash vs comma preference
- Bullet point and numbered list frequency

### Syntactic (via spaCy)
- Average sentence length and variance
- Passive vs active voice ratio
- Subordinate clause depth
- Paragraph count and average paragraph length

### Semantic
- Sentence embeddings via `sentence-transformers`
- Topic distribution via LDA
- Formality score (pretrained classifier)
- Sentiment polarity and subjectivity

---

## 🧪 Models & Evaluation

### Baseline — Classical ML
- Random Forest
- Gradient Boosting
- SVM with RBF kernel

### Main Model — Fine-tuned DistilBERT
- 5-class sequence classification
- Trained for 5 epochs on 1,000 samples

### Metrics Reported
- Per-class Precision, Recall, F1
- Confusion matrix
- Accuracy by prompt category

> *Results will be added here as training completes.*

---

## ⚔️ Adversarial Robustness Testing

| Attack | Method | Accuracy Impact |
|--------|--------|----------------|
| Paraphrase Attack | Rewrite 100 test samples with a separate LLM | *TBD* |
| Style Transfer Attack | Ask LLM to rewrite "in the style of" another model | *TBD* |

---

## 🔬 Interpretability

SHAP analysis on the best classical ML model to answer:
- Which features are most discriminative per model?
- Which two models are hardest to distinguish — and why?

---

## 🖥️ Demo App

An interactive Streamlit app that:
- Accepts any pasted text as input
- Returns predicted model + confidence scores for all 5 models
- Shows top features that drove the decision
- Visualizes embedding space clusters *(optional)*

```bash
streamlit run app/app.py
```

---

## 🚀 Getting Started

> ⚠️ **Note:** This project is currently in early setup. Steps below will be updated as the project progresses.

### Prerequisites
- Python 3.9+
- API keys for at least one LLM provider (OpenAI, Groq, or Gemini)

### Installation

```bash
git clone https://github.com/your-username/ai-model-fingerprinting.git
cd ai-model-fingerprinting
pip install -r requirements.txt
```

### Environment Setup

```bash
cp .env.example .env
# Add your API keys to .env
```

---

## 📅 Roadmap

- [ ] **Week 1** — Build prompt bank, query all 5 models, construct dataset, implement feature extraction, init GitHub repo
- [ ] **Week 2** — Train classical ML baselines, fine-tune DistilBERT, full evaluation
- [ ] **Week 3** — Adversarial attacks, SHAP analysis, Streamlit demo
- [ ] **Week 4** — Polish, write-up, HuggingFace upload, demo video

---

## 📋 Prerequisites

**Must Know**
- Python (comfortable, not just basics)
- Pandas & NumPy
- Scikit-learn (classification, pipelines, evaluation)
- Embeddings & cosine similarity
- Basic HuggingFace (loading models, running inference)

**Good to Know**
- Fine-tuning small transformers (DistilBERT level)
- spaCy for linguistic feature extraction
- SHAP for model interpretability
- Any LLM API (OpenAI, Groq, or Gemini)

---

## 📦 Deliverables

| # | Deliverable | Status |
|---|-------------|--------|
| 1 | Labeled Dataset (HuggingFace) | 🔲 Pending |
| 2 | Feature Extraction Pipeline | 🔲 Pending |
| 3 | Trained Classifiers + Evaluation | 🔲 Pending |
| 4 | Adversarial Robustness Report | 🔲 Pending |
| 5 | SHAP Interpretability Analysis | 🔲 Pending |
| 6 | Streamlit Demo App | 🔲 Pending |
| 7 | Clean GitHub Repository | ✅ In Progress |
| 8 | Demo Video (2–3 min) | 🔲 Pending |

---

## 🏆 Bonus Extensions (Stretch Goals)

- [ ] Expand to more models (Aya, Qwen, DeepSeek)
- [ ] Cross-lingual fingerprinting (Hindi or other regional languages)
- [ ] Zero-shot generalization on unseen models
- [ ] Temporal drift study (GPT-4 vs GPT-4o versions)
- [ ] Human vs AI boundary classification
- [ ] Publish dataset on HuggingFace

---

## 📄 License

This project is for educational and research purposes as part of the Opencode Club Monthly Project.

---

*Built as part of the Opencode Club AIML Monthly Project — NLP / LLM Track.*