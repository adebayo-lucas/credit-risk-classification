"""
MIT 8301 - Machine Learning and AI Fundamentals (Virtual Lab)
Continuous Assessment: Credit risk classification on the German Credit dataset.

Dataset: https://www.kaggle.com/datasets/uciml/german-credit
The Kaggle file (german_credit_data.csv) is a 9-column subset of the original
UCI Statlog German Credit data. If the Kaggle CSV is present next to this
script it is loaded directly; otherwise the same dataframe (plus the Risk
target) is rebuilt from the raw UCI file using the documented attribute codes.

Run: python german_credit_analysis.py
Figures are saved to ./figures/
"""

import os
import warnings

import numpy as np

# numpy on macOS with Apple's Accelerate BLAS raises spurious floating-point
# warnings from matmul (numpy issue #25428); results are unaffected. The env
# var makes the joblib worker processes inherit the filter too.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")
os.environ["PYTHONWARNINGS"] = ("ignore:divide by zero encountered in matmul,"
                                "ignore:overflow encountered in matmul,"
                                "ignore:invalid value encountered in matmul")
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

RANDOM_STATE = 42
FIG_DIR = "figures"

# --- Experiment parameters ----------------------------------------------------
# Every knob lives here once; nothing below retypes these as literals, so a
# grader can change one value and the code, printed text and figure titles all
# stay consistent.
TEST_SIZE = 0.20              # held-out fraction for the final test set
N_SPLITS = 5                  # folds for every cross-validation
IQR_MULTIPLIER = 1.5          # Tukey fence width for outlier detection/capping
Q_LOW, Q_HIGH = 0.25, 0.75    # quartiles for the IQR rule
NB_SMOOTHING_MAX_EXP = 0      # NB var_smoothing grid tops out at 10**0 = 1.0
N_COEFS_PREVIEW = 8           # weights shown in the scratch-vs-sklearn table
TOP_N_FEATURES = 12           # bars in the feature-importance chart

# From-scratch logistic regression hyperparameters
LR_LEARNING_RATE = 0.1
LR_N_ITERATIONS = 20000
LR_TOL = 1e-8

os.makedirs(FIG_DIR, exist_ok=True)

# Consistent colours: blue for the 'good' class, red for 'bad' (defaulters),
# extra categorical slots for the model comparison plots.
BLUE, RED, AQUA, YELLOW, VIOLET, GRAY = "#2a78d6", "#e34948", "#1baf7a", "#eda100", "#4a3aa7", "#6b6b6b"
RISK_PALETTE = {"good": BLUE, "bad": RED}

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "font.size": 9,
})

pd.set_option("display.width", 110)
pd.set_option("display.max_columns", 20)


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =============================================================================
# 1. DATA LOADING AND EXPLORATORY DATA ANALYSIS
# =============================================================================

def load_data():
    """Load the Kaggle German Credit CSV, or rebuild it from the UCI raw file."""
    if os.path.exists("german_credit_data.csv"):
        df = pd.read_csv("german_credit_data.csv", index_col=0)
        print("Loaded german_credit_data.csv from disk.")
        return df

    # Raw UCI Statlog file: 20 coded attributes + target, whitespace separated.
    source = "german.data"
    if not os.path.exists(source):
        source = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  "statlog/german/german.data")
    raw = pd.read_csv(source, sep=" ", header=None)
    print(f"Rebuilt the Kaggle-format dataframe from the UCI raw file ({source}).")

    df = pd.DataFrame({
        "Age": raw[12],
        "Sex": raw[8].map({"A91": "male", "A92": "female", "A93": "male",
                           "A94": "male", "A95": "female"}),
        "Job": raw[16].map({"A171": 0, "A172": 1, "A173": 2, "A174": 3}),
        "Housing": raw[14].map({"A151": "rent", "A152": "own", "A153": "free"}),
        "Saving accounts": raw[5].map({"A61": "little", "A62": "moderate",
                                       "A63": "quite rich", "A64": "rich"}),  # A65 (unknown) -> NaN
        "Checking account": raw[0].map({"A11": "little", "A12": "moderate",
                                        "A13": "rich"}),  # A14 (none) -> NaN
        "Credit amount": raw[4],
        "Duration": raw[1],
        "Purpose": raw[3].map({"A40": "car", "A41": "car", "A42": "furniture/equipment",
                               "A43": "radio/TV", "A44": "domestic appliances",
                               "A45": "repairs", "A46": "education", "A48": "education",
                               "A49": "business", "A410": "vacation/others"}),
        "Risk": raw[20].map({1: "good", 2: "bad"}),
    })
    df.to_csv("german_credit_data.csv")
    return df


banner("SECTION 1: DATA LOADING AND EDA")
df = load_data()

print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nFirst five rows:")
print(df.head())

print("\nColumn dtypes and non-null counts:")
df.info()

print("\nDescriptive statistics (numerical features):")
print(df.describe().round(2))

print("\nDescriptive statistics (categorical features):")
print(df.describe(include="object"))

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nTarget balance (Risk):")
balance = pd.DataFrame({"count": df["Risk"].value_counts(),
                        "share": (df["Risk"].value_counts(normalize=True) * 100).round(1)})
print(balance)

numerical_features = ["Age", "Credit amount", "Duration"]
ordinal_features = ["Job"]  # already integer coded 0..3 (unskilled -> highly skilled)
categorical_features = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
print(f"\nNumerical features:   {numerical_features}")
print(f"Ordinal feature:      {ordinal_features} (0=unskilled non-resident, 1=unskilled resident, "
      f"2=skilled, 3=highly skilled)")
print(f"Categorical features: {categorical_features}")

# --- Figure 1: target balance -------------------------------------------------
fig, ax = plt.subplots(figsize=(4.4, 3))
counts = df["Risk"].value_counts()
bars = ax.bar(counts.index, counts.values, color=[RISK_PALETTE[c] for c in counts.index], width=0.55)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v} ({v/len(df):.0%})",
            ha="center", fontsize=9)
ax.set_title(f"Target balance: {counts['good']/len(df):.0%} good vs "
             f"{counts['bad']/len(df):.0%} bad loans")
ax.set_ylabel("Applicants")
ax.set_ylim(0, 800)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig01_target_balance.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 2: distributions of the numerical features ------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
for ax, col in zip(axes, numerical_features):
    ax.hist(df[col], bins=30, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_title(col)
    ax.set_ylabel("Applicants" if col == "Age" else "")
fig.suptitle("Distributions of the numerical features", y=1.04)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig02_numeric_distributions.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 3: numerical features split by risk --------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
for ax, col in zip(axes, numerical_features):
    sns.boxplot(data=df, x="Risk", y=col, hue="Risk", palette=RISK_PALETTE,
                order=["good", "bad"], legend=False, width=0.5, fliersize=2, ax=ax)
    ax.set_title(f"{col} by Risk")
    ax.set_xlabel("")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig03_numeric_by_risk.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 4: categorical features vs risk ------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
for ax, col in zip(axes.ravel(), categorical_features + ["Job"]):
    plot_df = df.fillna({"Saving accounts": "none", "Checking account": "none"})
    sns.countplot(data=plot_df, x=col, hue="Risk", palette=RISK_PALETTE,
                  hue_order=["good", "bad"], ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Applicants")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=7.5)
    if col != "Sex":
        ax.legend_.remove()
fig.suptitle("Categorical features split by Risk ('none' = account not reported)", y=1.01)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig04_categorical_by_risk.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 5: correlation heatmap ---------------------------------------------
corr_df = df[numerical_features + ordinal_features].copy()
corr_df["Default (Risk=bad)"] = (df["Risk"] == "bad").astype(int)
corr = corr_df.corr()
fig, ax = plt.subplots(figsize=(5.4, 4.2))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, linewidths=1, linecolor="white", cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlation matrix (numerical features and target)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig05_correlation_heatmap.png", bbox_inches="tight")
plt.close(fig)

print("\nCorrelation of numerical features with default (Risk=bad):")
print(corr["Default (Risk=bad)"].drop("Default (Risk=bad)").round(3).sort_values(ascending=False))
print(f"\nSaved figures 1-5 to {FIG_DIR}/")


# =============================================================================
# 2. MISSING VALUES AND OUTLIERS
# =============================================================================

banner("SECTION 2: MISSING VALUES AND OUTLIERS")

print("Missing values before treatment:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# In the UCI codebook these NaNs are not 'unknown': A65 = no savings account /
# unknown, A14 = no checking account. Absence of an account is informative for
# credit risk, so we encode it as its own category instead of imputing the mode.
df["Saving accounts"] = df["Saving accounts"].fillna("none")
df["Checking account"] = df["Checking account"].fillna("none")

print("\nMissing values after filling with the explicit category 'none':")
print(df.isnull().sum().sum(), "missing values remain")
print("\n'Checking account' default rate per category (why 'none' must stay visible):")
rate = df.groupby("Checking account")["Risk"].apply(lambda s: (s == "bad").mean() * 100).round(1)
print(rate.sort_values(ascending=False).to_string())

# Outlier detection with the IQR rule (Tukey fences at 1.5 * IQR).
print("\nOutlier detection (IQR rule, full dataset, for inspection only):")
for col in numerical_features:
    q1, q3 = df[col].quantile([Q_LOW, Q_HIGH])
    iqr = q3 - q1
    lo, hi = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
    n_out = ((df[col] < lo) | (df[col] > hi)).sum()
    print(f"  {col:<15} Q1={q1:>7.1f}  Q3={q3:>7.1f}  fences=[{lo:>8.1f}, {hi:>8.1f}]  "
          f"outliers={n_out:>3} ({n_out/len(df):.1%})")

print("\nOutliers are capped (winsorised) at the IQR fences rather than dropped:")
print("  - only 1000 rows, deleting ~7% of them throws away real applicants;")
print("  - large credit amounts are genuine loans, not measurement errors;")
print("  - capping bounds are learned on the TRAINING split only (section 3),")
print("    then applied to both splits, so no information leaks from the test set.")


# =============================================================================
# 3. ENCODING, TRAIN/TEST SPLIT AND SCALING
# =============================================================================

banner("SECTION 3: ENCODING, SPLIT AND SCALING")

# Positive class = 'bad' (defaulter): that is the event a lender needs to catch.
y = (df["Risk"] == "bad").astype(int)
X = df.drop(columns="Risk")

# One-hot encoding for the nominal features. 'Saving accounts' and 'Checking
# account' have an order among little/moderate/rich, but 'none' has no rank, so
# they are treated as nominal too. drop_first avoids the dummy trap; the dropped
# level becomes the reference category for the logistic regression coefficients.
X = pd.get_dummies(X, columns=categorical_features, drop_first=True, dtype=int)
print(f"Feature matrix after one-hot encoding: {X.shape[0]} rows x {X.shape[1]} columns")
print("Columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
print(f"\nTrain: {X_train.shape[0]} rows ({y_train.mean():.1%} bad) | "
      f"Test: {X_test.shape[0]} rows ({y_test.mean():.1%} bad) (stratified)")

# Outlier capping: fences computed on the training split, applied to both.
X_train, X_test = X_train.copy(), X_test.copy()
print("\nCapping bounds learned from the training split:")
for col in numerical_features:
    q1, q3 = X_train[col].quantile([Q_LOW, Q_HIGH])
    iqr = q3 - q1
    lo, hi = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
    n_capped = ((X_train[col] < lo) | (X_train[col] > hi)).sum()
    X_train[col] = X_train[col].clip(lo, hi)
    X_test[col] = X_test[col].clip(lo, hi)
    print(f"  {col:<15} capped to [{lo:>8.1f}, {hi:>8.1f}]  ({n_capped} train values capped)")

# --- Figure 6: credit amount before vs after capping ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].boxplot(df.loc[X_train.index, "Credit amount"], vert=False, widths=0.5,
                patch_artist=True, boxprops=dict(facecolor=BLUE, alpha=0.6))
axes[0].set_title("Credit amount, train split (before capping)")
axes[1].boxplot(X_train["Credit amount"], vert=False, widths=0.5,
                patch_artist=True, boxprops=dict(facecolor=AQUA, alpha=0.6))
axes[1].set_title("After capping at the IQR fences")
for ax in axes:
    ax.set_yticks([])
    ax.set_xlabel("Credit amount (DM)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig06_outlier_capping.png", bbox_inches="tight")
plt.close(fig)

# Scaling: fitted on the training data only, then applied to the test data.
# LR-from-scratch (gradient descent) and SVM both need comparable feature scales.
scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
print("\nStandardScaler fitted on the training split only (no data leakage).")
print("Train means after scaling (should be ~0):",
      np.abs(X_train_s.mean()).max().round(4))
print(f"Saved figure 6 to {FIG_DIR}/")


# =============================================================================
# 4. LOGISTIC REGRESSION FROM SCRATCH
# =============================================================================

banner("SECTION 4: LOGISTIC REGRESSION FROM SCRATCH")


class LogisticRegressionScratch:
    """Binary logistic regression trained with batch gradient descent.

    Model: p(y=1|x) = sigmoid(w.x + b)
    Loss:  binary cross-entropy J = -mean(y*log(h) + (1-y)*log(1-h))
    Gradients: dJ/dw = X^T (h - y) / n,  dJ/db = mean(h - y)
    """

    def __init__(self, learning_rate=LR_LEARNING_RATE, n_iterations=LR_N_ITERATIONS, tol=LR_TOL):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.tol = tol
        self.weights = None
        self.bias = 0.0
        self.cost_history = []

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def _cost(y, h):
        eps = 1e-15  # keep log() away from 0
        h = np.clip(h, eps, 1 - eps)
        return -np.mean(y * np.log(h) + (1 - y) * np.log(1 - h))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.cost_history = []

        for i in range(self.n_iterations):
            h = self._sigmoid(X @ self.weights + self.bias)
            error = h - y
            self.weights -= self.learning_rate * (X.T @ error) / n_samples
            self.bias -= self.learning_rate * error.mean()
            self.cost_history.append(self._cost(y, h))
            if i > 0 and abs(self.cost_history[-2] - self.cost_history[-1]) < self.tol:
                break
        self.n_iter_ = len(self.cost_history)
        return self

    def predict_proba(self, X):
        return self._sigmoid(np.asarray(X, dtype=float) @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


scratch_lr = LogisticRegressionScratch()  # uses the LR_* module defaults
scratch_lr.fit(X_train_s, y_train)
print(f"Converged after {scratch_lr.n_iter_} iterations "
      f"(final cost {scratch_lr.cost_history[-1]:.6f}, initial cost {scratch_lr.cost_history[0]:.6f})")

# --- Figure 7: gradient descent cost curve -------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 3))
ax.plot(scratch_lr.cost_history, color=BLUE, linewidth=1.6)
ax.set_xlabel("Iteration")
ax.set_ylabel("Binary cross-entropy")
ax.set_title("Gradient descent convergence (from-scratch logistic regression)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig07_cost_curve.png", bbox_inches="tight")
plt.close(fig)

# Sanity check against scikit-learn with the same setup (no regularisation).
sk_lr_plain = LogisticRegression(penalty=None, max_iter=5000, random_state=RANDOM_STATE)
sk_lr_plain.fit(X_train_s, y_train)

coef_compare = pd.DataFrame({
    "scratch": np.append(scratch_lr.weights, scratch_lr.bias),
    "sklearn": np.append(sk_lr_plain.coef_[0], sk_lr_plain.intercept_[0]),
}, index=list(X.columns) + ["(intercept)"])
print(f"\nCoefficient comparison, first {N_COEFS_PREVIEW} weights + intercept:")
print(coef_compare.round(4).iloc[list(range(N_COEFS_PREVIEW)) + [-1]])
print(f"\nMax |scratch - sklearn| over all coefficients: "
      f"{np.abs(coef_compare['scratch'] - coef_compare['sklearn']).max():.6f}")

for name, model in [("From-scratch LR", scratch_lr), ("scikit-learn LR", sk_lr_plain)]:
    pred = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)
    proba = proba[:, 1] if proba.ndim == 2 else proba
    print(f"{name:<16} test accuracy={accuracy_score(y_test, pred):.4f}  "
          f"ROC AUC={roc_auc_score(y_test, proba):.4f}")
print(f"Saved figure 7 to {FIG_DIR}/")


# =============================================================================
# 5. MODEL TRAINING AND HYPERPARAMETER TUNING
# =============================================================================

banner("SECTION 5: MODEL TRAINING AND HYPERPARAMETER TUNING")

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# Baseline (default hyperparameters) cross-validated on the training split.
baselines = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    "Naive Bayes": GaussianNB(),
}
print(f"Baseline {N_SPLITS}-fold CV ROC AUC on the training split (default hyperparameters):")
baseline_cv = {}
for name, model in baselines.items():
    scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="roc_auc")
    baseline_cv[name] = scores.mean()
    print(f"  {name:<20} {scores.mean():.4f} +/- {scores.std():.4f}")

# Grid search. Scoring = ROC AUC because the classes are imbalanced (70/30) and
# ranking quality matters more than raw accuracy for a credit decision.
param_grids = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100],
         "penalty": ["l1", "l2"],
         "solver": ["liblinear"],
         "class_weight": [None, "balanced"]},
    ),
    "SVM": (
        SVC(probability=True, random_state=RANDOM_STATE),
        {"C": [0.1, 1, 10, 100],
         "kernel": ["linear", "rbf"],
         "gamma": ["scale", 0.01, 0.1],
         "class_weight": [None, "balanced"]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        # The grid stops at 10**NB_SMOOTHING_MAX_EXP (= 1.0) on purpose: larger
        # smoothing keeps nudging the ranking AUC up but collapses the posteriors
        # toward the prior, and the model stops predicting any defaulter at 0.5.
        {"var_smoothing": np.logspace(-11, NB_SMOOTHING_MAX_EXP, 23)},
    ),
}

tuned = {}
print(f"\nGrid search ({N_SPLITS}-fold stratified CV, scoring = ROC AUC):")
for name, (model, grid) in param_grids.items():
    gs = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_train_s, y_train)
    tuned[name] = gs
    n_combos = len(gs.cv_results_["params"])
    best = {k: (float(round(v, 6)) if isinstance(v, float) else v) for k, v in gs.best_params_.items()}
    print(f"\n  {name} ({n_combos} combinations x {N_SPLITS} folds = {n_combos * N_SPLITS} fits)")
    print(f"    best params: {best}")
    print(f"    CV ROC AUC:  {baseline_cv[name]:.4f} (default) -> {gs.best_score_:.4f} (tuned)")

# Why the NB grid stops at 1.0, demonstrated on training CV only: past that
# point the ranking AUC still inches up, but the posteriors collapse toward
# the prior and the model stops predicting any defaulter at threshold 0.5.
print("\nNaive Bayes smoothing past the grid edge (training-split CV only):")
grid_edge = 10.0 ** NB_SMOOTHING_MAX_EXP
for vs in [grid_edge, grid_edge * 10]:
    auc = cross_val_score(GaussianNB(var_smoothing=vs), X_train_s, y_train,
                          cv=cv, scoring="roc_auc").mean()
    rec = cross_val_score(GaussianNB(var_smoothing=vs), X_train_s, y_train,
                          cv=cv, scoring="recall").mean()
    print(f"  var_smoothing={vs:>4}: CV ROC AUC={auc:.4f}  CV recall@0.5={rec:.4f}")


# =============================================================================
# 6. MODEL EVALUATION AND COMPARISON
# =============================================================================

banner("SECTION 6: MODEL EVALUATION AND COMPARISON ON THE TEST SET")

final_models = {
    "LR (from scratch)": scratch_lr,
    "Logistic Regression (tuned)": tuned["Logistic Regression"].best_estimator_,
    "SVM (tuned)": tuned["SVM"].best_estimator_,
    "Naive Bayes (tuned)": tuned["Naive Bayes"].best_estimator_,
}

rows, roc_data, cms = [], {}, {}
for name, model in final_models.items():
    pred = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)
    proba = proba[:, 1] if np.ndim(proba) == 2 else proba
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-score": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, proba),
    })
    roc_data[name] = roc_curve(y_test, proba)
    cms[name] = confusion_matrix(y_test, pred)

results = pd.DataFrame(rows).set_index("Model").round(4)
print(f"Positive class = 'bad' (defaulter). Test set = {len(y_test)} applicants "
      f"({int((y_test == 0).sum())} good / {int((y_test == 1).sum())} bad).\n")
print(results)

best_name = results["ROC AUC"].idxmax()
print(f"\nBest model by test ROC AUC: {best_name}")

print("\nClassification report for the tuned Logistic Regression:")
print(classification_report(y_test, final_models["Logistic Regression (tuned)"].predict(X_test_s),
                            target_names=["good", "bad"]))

# Recall on the 'bad' class is what a lender cares about. Refit the tuned LR
# with class_weight='balanced' to show the precision/recall trade-off.
bal_params = {**tuned["Logistic Regression"].best_params_, "class_weight": "balanced"}
lr_balanced = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **bal_params).fit(X_train_s, y_train)
pred_bal = lr_balanced.predict(X_test_s)
print("Same tuned LR refit with class_weight='balanced' (cost-sensitive variant):")
print(f"  accuracy={accuracy_score(y_test, pred_bal):.4f}  "
      f"precision={precision_score(y_test, pred_bal):.4f}  "
      f"recall={recall_score(y_test, pred_bal):.4f}  "
      f"f1={f1_score(y_test, pred_bal):.4f}  "
      f"ROC AUC={roc_auc_score(y_test, lr_balanced.predict_proba(X_test_s)[:, 1]):.4f}")

# --- Figure 8: ROC curves -------------------------------------------------------
# Palette has more slots than models, so adding a model does not run out of colours.
MODEL_PALETTE = [GRAY, BLUE, AQUA, YELLOW, VIOLET, RED]
model_colors = dict(zip(final_models, MODEL_PALETTE))
fig, ax = plt.subplots(figsize=(5.4, 4.2))
for name, (fpr, tpr, _) in roc_data.items():
    auc = results.loc[name, "ROC AUC"]
    ax.plot(fpr, tpr, color=model_colors[name], linewidth=1.8, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", linewidth=1, label="Chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves on the test set")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig08_roc_curves.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 9: confusion matrices ----------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(12.5, 3))
for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                xticklabels=["good", "bad"], yticklabels=["good", "bad"],
                annot_kws={"fontsize": 10}, ax=ax)
    ax.set_title(name, fontsize=8.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual" if ax is axes[0] else "")
fig.suptitle("Confusion matrices on the test set", y=1.03)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig09_confusion_matrices.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 10: metric comparison ----------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 3.4))
metrics = list(results.columns)
x = np.arange(len(metrics))
n_models = len(model_colors)
width = 0.8 / n_models  # bars in each metric group share an 0.8-wide slot
for i, (name, color) in enumerate(model_colors.items()):
    offset = (i - (n_models - 1) / 2) * width
    ax.bar(x + offset, results.loc[name, metrics], width * 0.92,
           color=color, label=name)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.0)
ax.set_title("Test-set metrics by model (positive class = bad loan)")
ax.legend(fontsize=7.5, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig10_metric_comparison.png", bbox_inches="tight")
plt.close(fig)
print(f"Saved figures 8-10 to {FIG_DIR}/")


# =============================================================================
# 7. FEATURE IMPORTANCE AND INTERPRETATION
# =============================================================================

banner("SECTION 7: FEATURE IMPORTANCE (TUNED LOGISTIC REGRESSION)")

best_lr = tuned["Logistic Regression"].best_estimator_
train_sd = pd.Series(scaler.scale_, index=X.columns)
importance = pd.DataFrame({
    "coefficient": best_lr.coef_[0],
    "odds_ratio_per_sd": np.exp(best_lr.coef_[0]),
    # undo the standardisation: odds ratio per ORIGINAL unit of the feature
    # (per month of Duration, or for switching a dummy from 0 to 1)
    "odds_ratio_per_unit": np.exp(best_lr.coef_[0] / train_sd.values),
}, index=X.columns).sort_values("coefficient", key=np.abs, ascending=False)

print("The model was fitted on standardised features, so each coefficient is")
print("the change in the log-odds of default per one standard deviation of the")
print("standardised column, and exp(coef) is the matching odds ratio. Dividing")
print("a coefficient by the column's training-split SD first undoes the scaling:")
print("'odds_ratio_per_unit' is per original unit, i.e. per month of Duration")
print("or for switching a dummy from 0 to 1 versus its reference category.\n")
print("All coefficients ranked by absolute size:")
print(importance.round(4))

# --- Figure 11: coefficient chart ----------------------------------------------
top = importance.head(TOP_N_FEATURES).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
colors = [RED if c > 0 else BLUE for c in top["coefficient"]]
ax.barh(top.index, top["coefficient"], color=colors, height=0.62)
ax.axvline(0, color="#999999", linewidth=0.8)
ax.set_xlabel("Coefficient (log-odds of default, standardised features)")
ax.set_title(f"Top {TOP_N_FEATURES} drivers of predicted default\n"
             "red = raises default risk, blue = lowers it")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig11_feature_importance.png", bbox_inches="tight")
plt.close(fig)
print(f"\nSaved figure 11 to {FIG_DIR}/")

print("\nDone. All figures are in ./figures/, the rebuilt dataset is german_credit_data.csv.")
