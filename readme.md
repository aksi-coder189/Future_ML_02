# 🎫 Customer Support Ticket Classifier

A Streamlit web application that automatically classifies customer support tickets by **type** and assigns **priority levels** using a combination of machine learning and a rule-based scoring engine — built on the [Kaggle Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset).

---

## 📋 Table of Contents

- [Demo](#demo)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [Training the Models](#training-the-models)
- [Pages](#pages)
- [Priority Scoring Logic](#priority-scoring-logic)
- [Tech Stack](#tech-stack)

---

## ✨ Features

- **Automatic ticket classification** — predicts Ticket Type (Technical issue, Billing inquiry, Product inquiry, Cancellation request, Refund request) using a TF-IDF + Logistic Regression model
- **Smart priority scoring** — assigns Critical / High / Medium / Low priority via a transparent rule-based engine that uses the ticket subject, description keywords, and contact channel
- **Confidence charts** — bar charts showing probability distributions for both Type and Priority predictions
- **Recommended SLA** — automatically suggests a response deadline based on priority (1 hr → 72 hrs)
- **Dataset Overview page** — 10+ interactive charts analysing the full Kaggle dataset (distributions, demographics, trends, satisfaction ratings)
- **Ticket History** — searchable, filterable table of all tickets classified in the current session with CSV export
- **Session Analytics** — live pie and bar charts of your session's classifications
- **Quick Examples** — one-click example tickets covering all four priority levels

---

## 🗂️ Project Structure

```
support-ticket-classifier/
│
├── app.py                          # Main Streamlit application
├── train_models.ipynb              # Jupyter notebook to train & save ML models
├── customer_support_tickets.csv    # Dataset (place here after downloading)
├── requirements.txt                # Python dependencies
├── README.md
│
└── models/                         # Auto-created by train_models.ipynb
    ├── tfidf_vectorizer.pkl
    ├── category_model.pkl
    ├── priority_model.pkl
    └── subject_priority_map.pkl
```

---

## 📊 Dataset

**Source:** [Customer Support Ticket Dataset — Kaggle (suraj520)](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset)

**8,469 rows** · 17 columns · covers 2020–2021

| Column | Description |
|--------|-------------|
| `Ticket ID` | Unique ticket identifier |
| `Customer Name / Email / Age / Gender` | Customer demographics |
| `Product Purchased` | One of 42 products (iPhone, MacBook Pro, Adobe Photoshop…) |
| `Date of Purchase` | Purchase date |
| `Ticket Type` | Technical issue / Billing inquiry / Product inquiry / Cancellation request / Refund request |
| `Ticket Subject` | One of 16 subjects (Hardware issue, Data loss, Payment issue…) |
| `Ticket Description` | Free-text description of the problem |
| `Ticket Status` | Open / Pending Customer Response / Closed |
| `Resolution` | Resolution notes (if closed) |
| `Ticket Priority` | **Critical / High / Medium / Low** |
| `Ticket Channel` | Email / Phone / Chat / Social media |
| `First Response Time` | Timestamp of first agent response |
| `Customer Satisfaction Rating` | 1–5 star rating |

> **Note:** In the original Kaggle dataset the `Ticket Description` column contains a literal `{product_purchased}` placeholder that was never substituted. The app automatically fixes this on load by replacing it with the actual product name from `Product Purchased`.

---

## 🧠 How It Works

### Ticket Type — Machine Learning

```
Ticket Subject + Ticket Description
         │
         ▼
  TF-IDF Vectorizer
  (8,000 features, 1–2 word n-grams, sublinear TF)
         │
         ▼
  Logistic Regression  (C = 5.0)
         │
         ▼
  Ticket Type  +  Confidence %
```

The Ticket Type classifier is trained on the labelled dataset. Because the dataset assigns types somewhat randomly relative to description text, accuracy is ~21% (5-class random baseline is 20%) — essentially near-random. The model is kept for completeness; in practice the subject dropdown is the stronger signal.

### Priority — Rule-Based Scoring Engine

Priority is **not** predicted by the ML model (the dataset assigns priorities randomly, making the ML model unreliable). Instead, a transparent scoring engine is used:

```
score  =  subject_base_score × 3          (subject urgency, range 3–12)
       +  critical_keyword_hits × 15       (e.g. "data loss", "hacked")
       +  high_keyword_hits × 6            (e.g. "not working", "account locked")
       +  medium_keyword_hits × 2          (e.g. "flickering", "slow")
       -  low_keyword_hits × 3             (only when no critical/high signals present)
       +  urgency_words × 5               (e.g. "urgent", "asap", "emergency")
       +  4   (if channel = Phone)
       -  1   (if channel = Email)
       +  2   (if description > 200 chars)

Priority bands:
  score ≥ 24  →  Critical
  score ≥ 14  →  High
  score ≥  5  →  Medium
  score <  5  →  Low
```

---

## ⚙️ Installation

**Requirements:** Python 3.9+

```bash
# 1. Clone or download the project
git clone <your-repo-url>
cd support-ticket-classifier

# 2. Install dependencies
pip install -r requirements.txt
```

**requirements.txt**
```
streamlit>=1.32.0
scikit-learn>=1.4.0
pandas>=2.1.0
numpy>=1.26.0
joblib>=1.3.0
scipy>=1.11.0
matplotlib>=3.8.0
```

---

## 🚀 Running the App

### Step 1 — Download the dataset

Download `customer_support_tickets.csv` from [Kaggle](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) and place it in the same folder as `app.py`.

### Step 2 — Train the models

Open and run all cells in `train_models.ipynb`. This will create a `models/` folder containing the four `.pkl` files the app needs.

```bash
jupyter notebook train_models.ipynb
```

### Step 3 — Start the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` in your browser.

> If the `models/` folder is missing the app shows an error banner with instructions. The **Overview** page still works without models — it only needs the CSV.

---

## 📄 Pages

### 🏠 Overview
Full dataset analytics dashboard loaded from `customer_support_tickets.csv`.

| Section | Charts |
|---------|--------|
| KPI row | Total tickets · Products · Unique customers · Resolution rate · Avg satisfaction |
| Ticket Distribution | Bar — tickets by priority · Pie — tickets by type |
| Subject & Channel | Horizontal bars for all 16 subjects and 4 channels |
| Status & Demographics | Ticket status pie · Gender pie · Customer age histogram |
| Products & Satisfaction | Top 10 products by volume · Avg satisfaction per priority level |
| Trends & Cross-Analysis | Grouped bar — yearly tickets by priority · Heatmap — type × priority |
| Satisfaction Distribution | Full-width bar chart of 1–5 star ratings |
| Raw Data Browser | Searchable, paginated table of the full dataset |

### 📝 Classify Ticket
The main classification interface. Fill in:
- **Customer Name** (optional)
- **Product Purchased** (dropdown, 42 options)
- **Contact Channel** (Email / Phone / Chat / Social media)
- **Ticket Subject** (dropdown, 16 options)
- **Ticket Description** (free text)

Click **🔍 Classify Ticket** to get:
- Predicted Ticket Type + confidence bar chart
- Predicted Priority with colour-coded badge
- Recommended SLA response time
- Unique Ticket ID (TKT-XXXXX)

**Quick Examples** expander at the top pre-fills the form with realistic sample tickets across all four priority levels.

### 📋 Ticket History
Table of all tickets classified in the current session.

- Filter by **Priority** and/or **Type**
- **Keyword search** across descriptions
- **Export to CSV** button
- **Clear all** to reset the session

### 📊 Analytics
- ML model accuracy bar chart (Type: ~21%, Priority: ~26%)
- Model summary table (algorithm, features, dataset)
- Session analytics: priority pie chart, ticket type bar chart, channel breakdown table (only populated after classifying tickets)

---

## 🏷️ Priority Scoring Logic

### Subject base scores (1–4 scale, multiplied by 3)

| Score | Subjects |
|-------|---------|
| 4 — Critical | Data loss |
| 3 — High | Account access, Hardware issue, Network problem, Payment issue, Delivery problem |
| 2 — Medium | Software bug, Display issue, Cancellation request, Refund request, Installation support, Battery life, Peripheral compatibility |
| 1 — Low | Product compatibility, Product setup, Product recommendation |

### Keyword lists

**Critical keywords** (×15 each): `security breach`, `data loss`, `compromised`, `unauthorized access`, `emergency`, `corrupt data`, `completely broken`, `total failure`, `system down`, `hacked`, `identity theft`, `financial fraud`

**High keywords** (×6 each): `cannot connect`, `not turning on`, `app crashed`, `charged twice`, `double charged`, `account locked`, `not working`, `stopped working`, `keeps crashing`, `login failed`, `suspicious activity`, `locked out`

**Medium keywords** (×2 each): `slow`, `flickering`, `glitch`, `lag`, `delay`, `error message`, `freezes`, `battery drain`, `not syncing`, `randomly`

**Low keywords** (×−3, only when no critical/high signals): `how to`, `tutorial`, `compatible with`, `recommendation`, `first time`, `help setting up`, `guide me`

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Web framework | Streamlit |
| ML — Ticket Type | scikit-learn · TF-IDF + Logistic Regression |
| Priority engine | Custom rule-based scorer |
| Data processing | pandas · NumPy |
| Visualisation | matplotlib |
| Model serialisation | joblib |
| Dataset | Kaggle · suraj520 |

---

## 📝 License

MIT — free to use, modify and distribute.