# Task 4 — Data Science Tool Mastery

**Prepared by Nazmus Sakib · Machine Learning Engineer internship**

In this portfolio exercise, I use Python, pandas, NumPy, Matplotlib, Seaborn, Jupyter, and scikit-learn to explore and model the Breast Cancer Wisconsin Diagnostic dataset. I turn the label **malignant** into the positive class so that recall is explicitly reported for the class of interest. I compare a scaled logistic-regression pipeline with a random forest, using a stratified holdout and cross-validation on the training portion.

## Project contents

- `Task_4_Data_Science_Tool_Mastery_Report.docx` — report with exercises, results, figures, citations, and limitations.
- `Task4_Data_Science_Tool_Mastery.ipynb` — executed notebook walkthrough.
- `analyze_tool_mastery.py` — reusable analysis, model evaluation, data audit, and chart-generation script.
- `data/breast_cancer_diagnostic.csv` — tabular copy exported from scikit-learn's included UCI dataset.
- `outputs/` — audit, environment versions, grouped feature summary, CV/test metrics, held-out predictions, and confusion matrices.
- `figures/` — class balance, feature distribution, model metrics, and confusion-matrix charts.
- `form_description.txt` — copy-ready description for YuvaIntern.
- `DATA_ATTRIBUTION.txt` — source and license attribution.

## Reproduce

Python 3.10 or newer is recommended. From this directory:

```bash
python -m venv .venv
# Activate .venv for your operating system
pip install -r requirements.txt
python analyze_tool_mastery.py
jupyter lab
```

Open `Task4_Data_Science_Tool_Mastery.ipynb` to follow the exercises cell by cell. The dataset is loaded from scikit-learn's packaged copy, so the script does not require downloading a separate data file. Seeds, package versions, data audit, model split, metrics, and figures are recorded in the project.

## Methods and limits

The analysis uses an 80/20 stratified train/test split with `random_state=42`. A five-fold stratified cross-validation estimates performance only on the training split; the held-out test set is used for the final comparison. Standardization for logistic regression is inside a scikit-learn `Pipeline`, so each fold fits its scaler only on that fold's training data. Recall, precision, F1, ROC-AUC, specificity, and confusion matrices are reported with malignant as the positive class.

This historical educational benchmark is not a medical device. The reported metrics do not validate clinical use, generalization to current patients or other settings, or decisions about diagnosis and care. Model comparison on one small dataset is a learning exercise, not a deployment recommendation.

## Sources

- UCI dataset page and citation: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- scikit-learn dataset loader: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- Pipeline: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- train/test split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
