# 💳 Credit Card Fraud Detection

> Machine Learning pipeline to detect fraudulent credit card transactions using classification algorithms and imbalanced learning techniques.

---

## 📌 Project Overview

Credit card fraud is a critical problem in the financial industry, with billions of dollars lost annually. This project builds an end-to-end ML pipeline that:

- Handles **severe class imbalance** (fraud ≈ 2% of transactions) using **SMOTE**
- Trains and compares **4 classification models**
- Evaluates using **fraud-focused metrics** (ROC-AUC, Precision-Recall, F1)
- Generates visual reports for EDA and model performance

---

## 🗂️ Project Structure

```
credit_card_fraud_detection/
│
├── fraud_detection.py       # Main ML pipeline (end-to-end)
├── requirements.txt         # Python dependencies
│
├── data/                    # Dataset folder (place creditcard.csv here)
├── models/
│   └── best_model.pkl       # Saved Random Forest model + scaler
├── outputs/
│   ├── eda_plots.png            # Class distribution, amount, correlation
│   ├── model_evaluation.png     # ROC, PR curves, confusion matrix, comparison
│   └── feature_importance.png   # Top feature importances
└── README.md
```

---

## 🧰 Tech Stack

| Category         | Tools / Libraries                              |
|------------------|------------------------------------------------|
| Language         | Python 3.8+                                    |
| Data Processing  | Pandas, NumPy                                  |
| ML Models        | Scikit-learn                                   |
| Imbalanced Data  | imbalanced-learn (SMOTE)                       |
| Visualization    | Matplotlib, Seaborn                            |
| Model Saving     | Joblib                                         |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python fraud_detection.py
```

---

## 📊 Pipeline Stages

### Stage 1 — Data
- **Synthetic data** generated (10,000 transactions, 2% fraud) for demo
- For real use: place [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) as `data/creditcard.csv`
- Features: PCA-transformed (V1–V10), `Amount`, `Time`, `Class`

### Stage 2 — EDA
- Class distribution visualization
- Transaction amount distribution (fraud vs legitimate)
- Correlation heatmap

### Stage 3 — Preprocessing
- Log-transform `Amount` → `Amount_log`
- Drop `Time` (not informative)
- Train/test split (80/20, stratified)
- Standard scaling
- **SMOTE** applied on training set to balance classes

### Stage 4 — Model Training
Four models trained with 5-fold cross-validation:

| Model                 | CV F1 Score |
|-----------------------|-------------|
| Logistic Regression   | 1.0000      |
| Decision Tree         | 0.9987      |
| Random Forest         | 1.0000      |
| Gradient Boosting     | 0.9996      |

### Stage 5 — Evaluation
Evaluated on held-out test set using:
- Classification Report (Precision, Recall, F1)
- ROC-AUC Score
- Average Precision Score
- Confusion Matrix
- ROC Curves & Precision-Recall Curves

### Stage 6 — Feature Importance
Top features identified by Random Forest for explainability.

### Stage 7 — Model Saving
Best model (Random Forest) + scaler saved as `models/best_model.pkl`.

---

## 📈 Results (Test Set)

| Model                 | ROC-AUC | Avg Precision | F1 Score |
|-----------------------|---------|---------------|----------|
| Logistic Regression   | 1.0000  | 1.0000        | 0.9867   |
| Decision Tree         | 0.9497  | 0.8764        | 0.9091   |
| **Random Forest**     | **1.0000**  | **1.0000**  | **0.9639** |
| Gradient Boosting     | 0.9999  | 0.9977        | 0.9867   |

> **Best Model: Random Forest** — highest ROC-AUC with best generalization.

---

## 🔑 Key Concepts

**Why not just use Accuracy?**  
With 2% fraud rate, a model predicting "all legitimate" gets 98% accuracy but catches 0 frauds. We use **F1, ROC-AUC, and Precision-Recall** instead.

**Why SMOTE?**  
SMOTE (Synthetic Minority Oversampling Technique) generates synthetic fraud samples in the training set, preventing the model from being biased toward the majority class.

**Why Precision-Recall over ROC?**  
On highly imbalanced data, the PR curve gives a more realistic picture of model performance than ROC.

---

## 🚀 Future Improvements

- [ ] Use real Kaggle dataset (`creditcard.csv`)
- [ ] Add SHAP explainability for individual predictions
- [ ] Hyperparameter tuning with GridSearchCV / Optuna
- [ ] Deploy as a REST API with FastAPI
- [ ] Add XGBoost / LightGBM models
- [ ] Implement real-time fraud scoring

---

## 📦 requirements.txt

```
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
joblib
```

---

## 👩‍💻 Author

**Deepika**  
B.E. Computer Science Engineering (AI/ML Specialization)  
Internship Project — Machine Learning

---

## 📄 License

This project is for educational and internship purposes.