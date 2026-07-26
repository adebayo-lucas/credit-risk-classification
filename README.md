# Credit Risk Classification (German Credit)

Predicting loan default on the German Credit dataset. One script runs the whole thing end to end: EDA, cleaning, three classifiers, hyperparameter tuning, evaluation, and feature importance. Logistic regression is implemented from scratch and checked against scikit-learn.

Built for MIT 8301 (Machine Learning and AI Fundamentals).

## Dataset

[German Credit Risk on Kaggle](https://www.kaggle.com/datasets/uciml/german-credit) — 1,000 loan applicants, 70% repaid (good) and 30% defaulted (bad).

The Kaggle CSV is a 9-column extract of the original UCI Statlog German Credit data. Kaggle needs a login, so `german.data` (the raw UCI file, public) is included here and the script rebuilds the exact Kaggle-format table from it. Drop in `german_credit_data.csv` yourself and it uses that instead.

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python german_credit_analysis.py
```

Takes about 45 seconds, most of it the 550 cross-validation fits. Everything is seeded with `random_state=42`, so you get the same numbers every time.

## What it produces

- `german_credit_data.csv` — the dataset in Kaggle format, rebuilt from `german.data`
- `figures/fig01…fig11.png` — target balance, distributions, boxplots by risk, correlation heatmap, outlier capping, the gradient-descent cost curve, ROC curves, confusion matrices, the metric comparison, and the feature-importance chart
- All the tables and metrics printed to the console

## What's inside the script

- **EDA** — shape, dtypes, descriptive stats, class balance, feature types, and the visualisations above
- **Cleaning** — missing account values kept as their own `none` category (they carry real signal: the no-checking-account group defaults at 11.7% versus 49.3% for the low-balance group), outliers capped at the IQR fences using bounds learned on the training split only
- **Encoding and scaling** — one-hot for nominal features, `StandardScaler` fitted on the training split after the split, so no leakage
- **Logistic regression from scratch** — sigmoid, binary cross-entropy, vectorised batch gradient descent, early stopping. Converges in 906 iterations and matches scikit-learn's coefficients to within 0.004
- **Three models** — logistic regression, SVM, Gaussian Naive Bayes, tuned with `GridSearchCV` on ROC AUC (the classes are imbalanced, so ranking beats accuracy)
- **Evaluation** — accuracy, precision, recall, F1, ROC AUC on the held-out test set, plus a `class_weight='balanced'` variant to show the recall trade-off
- **Feature importance** — ranked coefficients from the best model, with odds ratios per standard deviation and per original unit

## Results

Tuned logistic regression wins on the test set: ROC AUC 0.757, ahead of SVM (0.730) and Naive Bayes (0.704). Checking-account status and loan duration are the strongest drivers of predicted default.

Every knob (test size, fold count, IQR multiplier, grid bounds) lives in one constants block at the top of the script, so it's easy to change and re-run.
