"""Reproducible Task 4 tool-mastery workflow on the UCI Breast Cancer Diagnostic data."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
FIG_DIR = ROOT / 'figures'
OUT_DIR = ROOT / 'outputs'


def load_data():
    """Load the original UCI data copy distributed with scikit-learn."""
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    malignant_code = list(bunch.target_names).index('malignant')
    y = (bunch.target == malignant_code).astype(int).rename('malignant')
    frame = X.copy()
    frame['diagnosis'] = np.where(y == 1, 'malignant', 'benign')
    return bunch, X, y, frame


def audit_data(bunch, X, y, frame):
    counts = y.value_counts().sort_index()
    return {
        'n_rows': int(len(X)),
        'n_features': int(X.shape[1]),
        'missing_feature_values': int(X.isna().sum().sum()),
        'duplicate_rows_including_target': int(frame.duplicated().sum()),
        'malignant_positive_n': int(counts.get(1, 0)),
        'benign_n': int(counts.get(0, 0)),
        'feature_columns': list(X.columns),
        'original_target_names': list(bunch.target_names),
        'positive_label': 'malignant',
        'negative_label': 'benign',
    }


def build_models():
    """Scale inside a Pipeline for logistic regression; trees use raw units."""
    return {
        'Logistic regression': make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)
        ),
        'Random forest': RandomForestClassifier(
            n_estimators=400, class_weight='balanced', random_state=42, n_jobs=-1
        ),
    }


def evaluate_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall',
               'f1': 'f1', 'roc_auc': 'roc_auc'}
    metrics, cv_rows, matrices, predictions = [], [], {}, []
    fitted = {}
    for name, estimator in models.items():
        cv_result = cross_validate(estimator, X_train, y_train, cv=cv,
                                   scoring=scoring, return_train_score=False, n_jobs=1)
        row = {'model': name}
        for metric in scoring:
            vals = cv_result[f'test_{metric}']
            row[f'{metric}_mean'] = float(vals.mean())
            row[f'{metric}_std'] = float(vals.std(ddof=1))
        cv_rows.append(row)

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        y_score = estimator.predict_proba(X_test)[:, list(estimator.classes_).index(1)]
        cm = confusion_matrix(y_test, y_pred, labels=[1, 0])
        tp, fn, fp, tn = cm.ravel()
        metrics.append({
            'model': name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_malignant': precision_score(y_test, y_pred, pos_label=1, zero_division=0),
            'recall_malignant': recall_score(y_test, y_pred, pos_label=1, zero_division=0),
            'f1_malignant': f1_score(y_test, y_pred, pos_label=1, zero_division=0),
            'roc_auc_malignant': roc_auc_score(y_test, y_score),
            'specificity_benign': tn / (tn + fp) if (tn + fp) else float('nan'),
            'true_malignant': int(tp), 'missed_malignant': int(fn),
            'false_malignant': int(fp), 'true_benign': int(tn),
        })
        matrices[name] = cm
        predictions.append(pd.DataFrame({
            'row_index': y_test.index, 'true_diagnosis': np.where(y_test.to_numpy() == 1, 'malignant', 'benign'),
            'predicted_diagnosis': np.where(y_pred == 1, 'malignant', 'benign'),
            'malignant_score': y_score, 'model': name,
        }))
        fitted[name] = estimator
    return {
        'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
        'models': fitted, 'metrics': pd.DataFrame(metrics), 'cv_summary': pd.DataFrame(cv_rows),
        'confusion_matrices': matrices, 'predictions': pd.concat(predictions, ignore_index=True),
    }


def make_figures(frame, results, output_dir=FIG_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', context='notebook')
    colors = {'benign': '#2E86AB', 'malignant': '#E07A32'}

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    counts = frame['diagnosis'].value_counts().reindex(['benign', 'malignant'])
    ax.bar(counts.index, counts.values, color=[colors[k] for k in counts.index])
    ax.set(title='Class distribution in the full dataset', xlabel='Reference label', ylabel='Samples')
    for i, value in enumerate(counts.values): ax.text(i, value + 4, str(value), ha='center')
    fig.tight_layout(); fig.savefig(output_dir/'class_balance.png', dpi=180, bbox_inches='tight'); plt.close(fig)

    feature = 'mean radius'
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sns.violinplot(data=frame, x='diagnosis', y=feature, order=['benign','malignant'],
                   hue='diagnosis', palette=colors, legend=False, inner='quartile', ax=ax)
    ax.set(title='Distribution of mean radius by reference label', xlabel='Reference label', ylabel='Mean radius (feature units)')
    fig.tight_layout(); fig.savefig(output_dir/'feature_distribution.png', dpi=180, bbox_inches='tight'); plt.close(fig)

    met = results['metrics'].melt(id_vars='model', value_vars=['precision_malignant','recall_malignant','f1_malignant','roc_auc_malignant'],
                                  var_name='metric', value_name='score')
    met['metric'] = met.metric.map({'precision_malignant':'Precision','recall_malignant':'Recall',
                                    'f1_malignant':'F1','roc_auc_malignant':'ROC-AUC'})
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    sns.barplot(data=met, x='metric', y='score', hue='model', palette=['#246A73','#E07A32'], ax=ax)
    ax.set(title='Held-out test metrics (malignant is the positive class)', xlabel='', ylabel='Score', ylim=(0,1.05))
    ax.legend(title='', frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_dir/'model_metrics.png', dpi=180, bbox_inches='tight'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    for ax, (name, cm) in zip(axes, results['confusion_matrices'].items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, square=True, ax=ax,
                    xticklabels=['Malignant','Benign'], yticklabels=['Malignant','Benign'])
        ax.set(title=name, xlabel='Predicted label', ylabel='Actual label')
    fig.suptitle('Held-out confusion matrices', y=1.02)
    fig.tight_layout(); fig.savefig(output_dir/'confusion_matrices.png', dpi=180, bbox_inches='tight'); plt.close(fig)


def save_outputs(bunch, X, y, frame, audit, results):
    DATA_DIR.mkdir(parents=True, exist_ok=True); OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATA_DIR/'breast_cancer_diagnostic.csv', index=False)
    (OUT_DIR/'dataset_audit.json').write_text(json.dumps(audit, indent=2))
    grouped = frame.groupby('diagnosis').agg(
        n=('diagnosis','size'),
        mean_radius_mean=('mean radius','mean'),
        mean_radius_median=('mean radius','median'),
        mean_area_median=('mean area','median'),
        mean_concave_points_median=('mean concave points','median'),
    )
    grouped.to_csv(OUT_DIR/'grouped_feature_summary.csv', float_format='%.4f')
    (OUT_DIR/'environment.txt').write_text(
        f'Python {sys.version.split()[0]}\nscikit-learn {sklearn.__version__}\n'
        f'pandas {pd.__version__}\nNumPy {np.__version__}\n'
        f'matplotlib {matplotlib.__version__}\nseaborn {sns.__version__}\n'
    )
    results['metrics'].to_csv(OUT_DIR/'test_metrics.csv', index=False, float_format='%.4f')
    results['cv_summary'].to_csv(OUT_DIR/'training_cv_metrics.csv', index=False, float_format='%.4f')
    results['predictions'].to_csv(OUT_DIR/'test_predictions.csv', index=False, float_format='%.6f')
    for name, cm in results['confusion_matrices'].items():
        slug = 'logistic_regression' if name == 'Logistic regression' else 'random_forest'
        pd.DataFrame(cm, index=['actual_malignant','actual_benign'], columns=['pred_malignant','pred_benign']).to_csv(OUT_DIR/f'{slug}_confusion_matrix.csv')
    make_figures(frame, results)


def run_analysis(save=True):
    bunch, X, y, frame = load_data()
    audit = audit_data(bunch, X, y, frame)
    if audit['n_rows'] != 569 or audit['n_features'] != 30 or audit['missing_feature_values'] != 0:
        raise ValueError(f"Unexpected dataset shape/quality: {audit}")
    results = evaluate_models(X, y)
    if save: save_outputs(bunch, X, y, frame, audit, results)
    return bunch, X, y, frame, audit, results


def main():
    _, _, _, frame, audit, results = run_analysis(save=True)
    print('Dataset audit:', json.dumps({k:v for k,v in audit.items() if k!='feature_columns'}, indent=2))
    print('\nCross-validation (training split only):\n', results['cv_summary'].round(3).to_string(index=False))
    print('\nHeld-out test metrics:\n', results['metrics'].round(3).to_string(index=False))
    print('\nSaved dataset, outputs, and four figures under', ROOT)


if __name__ == '__main__':
    main()
