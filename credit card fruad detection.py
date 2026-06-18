"""
Credit Card Fraud Detection ML Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score
)
from imblearn.over_sampling import SMOTE
import joblib
import os

# ─────────────────────────────────────────────
# 1. DATA GENERATION (synthetic for demo)
# ─────────────────────────────────────────────

def generate_synthetic_data(n_samples=10000, fraud_ratio=0.02, random_state=42):
    """Generate synthetic credit card transaction data."""
    np.random.seed(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        'V1':  np.random.normal(-0.5, 1.5, n_legit),
        'V2':  np.random.normal(0.2,  1.2, n_legit),
        'V3':  np.random.normal(1.0,  1.3, n_legit),
        'V4':  np.random.normal(0.1,  1.0, n_legit),
        'V5':  np.random.normal(-0.2, 1.1, n_legit),
        'V6':  np.random.normal(0.0,  1.0, n_legit),
        'V7':  np.random.normal(0.3,  1.2, n_legit),
        'V8':  np.random.normal(-0.1, 0.8, n_legit),
        'V9':  np.random.normal(0.4,  1.0, n_legit),
        'V10': np.random.normal(-0.3, 1.1, n_legit),
        'Amount': np.abs(np.random.exponential(50, n_legit)),
        'Time': np.sort(np.random.uniform(0, 172800, n_legit)),
        'Class': 0
    })

    # Fraudulent transactions
    fraud = pd.DataFrame({
        'V1':  np.random.normal(2.5,  2.0, n_fraud),
        'V2':  np.random.normal(-3.0, 2.5, n_fraud),
        'V3':  np.random.normal(-4.0, 2.0, n_fraud),
        'V4':  np.random.normal(3.5,  2.0, n_fraud),
        'V5':  np.random.normal(-2.5, 1.8, n_fraud),
        'V6':  np.random.normal(-1.0, 1.5, n_fraud),
        'V7':  np.random.normal(-3.5, 2.0, n_fraud),
        'V8':  np.random.normal(0.8,  1.5, n_fraud),
        'V9':  np.random.normal(-2.0, 1.8, n_fraud),
        'V10': np.random.normal(3.0,  2.0, n_fraud),
        'Amount': np.abs(np.random.exponential(120, n_fraud)),
        'Time': np.random.uniform(0, 172800, n_fraud),
        'Class': 1
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=random_state)
    return df


# ─────────────────────────────────────────────
# 2. EDA & VISUALIZATION
# ─────────────────────────────────────────────

def run_eda(df, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 55)
    print("DATASET OVERVIEW")
    print("=" * 55)
    print(f"Shape        : {df.shape}")
    print(f"Transactions : {len(df):,}")
    print(f"Features     : {df.shape[1] - 1}")
    print(f"Fraud count  : {df['Class'].sum():,} ({df['Class'].mean()*100:.2f}%)")
    print(f"Missing vals : {df.isnull().sum().sum()}")
    print()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Credit Card Fraud Detection — EDA', fontsize=14, fontweight='bold')

    # Class distribution
    counts = df['Class'].value_counts()
    axes[0].bar(['Legitimate', 'Fraud'], counts.values, color=['#2ecc71', '#e74c3c'], edgecolor='black')
    axes[0].set_title('Class Distribution')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 10, f'{v:,}', ha='center', fontweight='bold')

    # Amount distribution
    axes[1].hist(df[df['Class']==0]['Amount'], bins=50, alpha=0.6, color='#2ecc71', label='Legitimate')
    axes[1].hist(df[df['Class']==1]['Amount'], bins=50, alpha=0.7, color='#e74c3c', label='Fraud')
    axes[1].set_title('Transaction Amount Distribution')
    axes[1].set_xlabel('Amount')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()

    # Correlation heatmap (subset)
    corr = df[['V1','V2','V3','V4','V5','Amount','Class']].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[2], linewidths=0.5)
    axes[2].set_title('Correlation Heatmap (Subset)')

    plt.tight_layout()
    path = os.path.join(output_dir, 'eda_plots.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] EDA plots saved → {path}")


# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df):
    # Log-transform Amount, drop Time
    df = df.copy()
    df['Amount_log'] = np.log1p(df['Amount'])
    df = df.drop(columns=['Time', 'Amount'])

    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # SMOTE to handle class imbalance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)

    print(f"[✓] After SMOTE — Train: {len(X_train_res):,} | Class 0: {(y_train_res==0).sum():,} | Class 1: {(y_train_res==1).sum():,}")

    return X_train_res, X_test_sc, y_train_res, y_test, scaler, X.columns.tolist()


# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    models = {
        'Logistic Regression':   LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
        'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting':     GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    print("\n" + "=" * 55)
    print("CROSS-VALIDATION SCORES (F1, Stratified 5-Fold)")
    print("=" * 55)

    trained = {}
    for name, model in models.items():
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
        print(f"  {name:<25} F1: {scores.mean():.4f} ± {scores.std():.4f}")
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────

def evaluate_models(models, X_test, y_test, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 55)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 55)

    results = {}
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Model Evaluation — Credit Card Fraud Detection', fontsize=13, fontweight='bold')
    ax_roc, ax_pr, ax_cm, ax_bar = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    colors = ['#3498db', '#e67e22', '#2ecc71', '#9b59b6']

    for idx, (name, model) in enumerate(models.items()):
        y_pred   = model.predict(X_test)
        y_prob   = model.predict_proba(X_test)[:, 1]

        roc_auc  = roc_auc_score(y_test, y_prob)
        avg_prec = average_precision_score(y_test, y_prob)
        f1       = f1_score(y_test, y_pred)
        results[name] = {'ROC-AUC': roc_auc, 'Avg Precision': avg_prec, 'F1': f1}

        print(f"\n{'─'*45}")
        print(f"  {name}")
        print(f"{'─'*45}")
        print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))
        print(f"  ROC-AUC : {roc_auc:.4f}")
        print(f"  Avg Prec: {avg_prec:.4f}")

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, label=f'{name} ({roc_auc:.3f})', color=colors[idx])

        # PR curve
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(rec, prec, label=f'{name} (AP={avg_prec:.3f})', color=colors[idx])

    # ROC
    ax_roc.plot([0,1],[0,1],'k--', alpha=0.4)
    ax_roc.set_title('ROC Curves')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.legend(fontsize=8)
    ax_roc.grid(alpha=0.3)

    # PR
    ax_pr.set_title('Precision-Recall Curves')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.legend(fontsize=8)
    ax_pr.grid(alpha=0.3)

    # Confusion matrix — best model (Random Forest)
    best_model = models['Random Forest']
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'])
    ax_cm.set_title('Confusion Matrix — Random Forest')
    ax_cm.set_xlabel('Predicted')
    ax_cm.set_ylabel('Actual')

    # Bar comparison
    names  = list(results.keys())
    roc_vals = [results[n]['ROC-AUC'] for n in names]
    f1_vals  = [results[n]['F1']       for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax_bar.bar(x - w/2, roc_vals, w, label='ROC-AUC', color='#3498db')
    ax_bar.bar(x + w/2, f1_vals,  w, label='F1 Score', color='#e74c3c')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax_bar.set_ylim(0.7, 1.02)
    ax_bar.set_title('Model Comparison')
    ax_bar.legend()
    ax_bar.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'model_evaluation.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[✓] Evaluation plots saved → {path}")

    return results


# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def plot_feature_importance(model, feature_names, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:12]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(idx)), importances[idx], color='#3498db', edgecolor='black')
    plt.xticks(range(len(idx)), [feature_names[i] for i in idx], rotation=45, ha='right')
    plt.title('Top 12 Feature Importances — Random Forest')
    plt.ylabel('Importance Score')
    plt.tight_layout()
    path = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Feature importance saved → {path}")


# ─────────────────────────────────────────────
# 7. SAVE BEST MODEL
# ─────────────────────────────────────────────

def save_model(model, scaler, path='models/best_model.pkl'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({'model': model, 'scaler': scaler}, path)
    print(f"[✓] Model saved → {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("\n🔍 Credit Card Fraud Detection — Starting Pipeline\n")

    # Step 1: Data
    df = generate_synthetic_data(n_samples=10000)

    # Step 2: EDA
    run_eda(df)

    # Step 3: Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # Step 4: Train
    models = train_models(X_train, y_train)

    # Step 5: Evaluate
    results = evaluate_models(models, X_test, y_test)

    # Step 6: Feature importance
    plot_feature_importance(models['Random Forest'], feature_names)

    # Step 7: Save
    save_model(models['Random Forest'], scaler)

    print("\n" + "=" * 55)
    print("✅  PIPELINE COMPLETE")
    print("=" * 55)
    print("\nOutputs:")
    print("  outputs/eda_plots.png")
    print("  outputs/model_evaluation.png")
    print("  outputs/feature_importance.png")
    print("  models/best_model.pkl")