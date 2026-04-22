# 📉 Telco Customer Churn Prediction

A machine learning project to predict customer churn for a telecom company using the Telco Customer Churn dataset. The notebook covers end-to-end data analysis, preprocessing, model training, evaluation, and model persistence.

---

## 📁 Project Structure

```
CH/
├── data/
│   └── TelcoCustomerChurn.csv       # Raw dataset
├── models/
│   └── best_model.pkl               # Saved best-performing model
└── notebooks/
    └── churn_analysis.ipynb         # Main analysis notebook
```

---

## 📊 Dataset

- **Source:** Telco Customer Churn dataset
- **Rows:** 7,043
- **Columns:** 21
- **Target Variable:** `Churn` (Yes / No)

The dataset includes customer demographics, account information, and subscribed services such as phone, internet, streaming, and support.

---

## 🔧 Libraries Used

| Category | Libraries |
|---|---|
| Data Manipulation | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Modeling | `scikit-learn` |
| Model Persistence | `joblib` |

---

## 🚀 Workflow

1. **Data Loading** — Load CSV and inspect shape, memory, and basic stats
2. **Exploratory Data Analysis (EDA)** — Distribution plots, churn rates, correlations
3. **Preprocessing** — Label encoding, standard scaling, column transformers via `Pipeline`
4. **Model Training** — Three classifiers trained and compared:
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
5. **Evaluation** — Each model evaluated on Accuracy, Precision, Recall, F1, and ROC-AUC
6. **Model Selection & Saving** — Best model selected by ROC-AUC and saved to `models/best_model.pkl`

---

## 📈 Model Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7447 | 0.5114 | 0.7844 | 0.6191 | **0.8434** |
| Random Forest | 0.7825 | 0.6130 | 0.4825 | 0.5400 | 0.8114 |
| Gradient Boosting | 0.8003 | 0.6585 | 0.5094 | 0.5745 | 0.8399 |

> **Best Model: Logistic Regression** (highest ROC-AUC of 0.8434)

---

## ▶️ Getting Started

**1. Clone the repository**
```bash
git clone <your-repo-url>
cd CH
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

**3. Run the notebook**
```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

---

## 💾 Loading the Saved Model

```python
import joblib
from pathlib import Path

model = joblib.load(Path("models/best_model.pkl"))
predictions = model.predict(X_new)
```

---

## 📋 Requirements

- Python 3.10+
- Jupyter Notebook / JupyterLab
