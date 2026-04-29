# xContact — Expected Contact Quality Model
### Project Spec & Implementation Roadmap

---

## Overview

**xContact** is a multiclass ML model that predicts the quality of contact on a batted ball given pitch context, game state, and batter/pitcher matchup. The target variable has four classes: **Ground Ball**, **Fly Ball**, **Line Drive**, and **Pop Up**.

The project is framed as a portfolio piece targeting fintech/sports analytics roles, with a dual deliverable: a trained XGBoost classifier and an interactive Streamlit dashboard functioning as a scouting tool.

---

## Dataset

**Source:** Pitch-by-pitch game data collected manually during the season.

**Scale:** Full season — 10,000+ rows.

**Key columns:**

| Column | Description |
|---|---|
| `Half_Inning` | Top / Bottom |
| `Inning` | Inning number |
| `Outs` | Outs at time of pitch |
| `Balls` / `Strikes` | Count |
| `Count` | String representation (e.g. `'1-2'`) |
| `Batter_Team` / `Pitcher_Team` | Team names |
| `Date` | Game date |
| `Batter` / `Pitcher` | Player names |
| `Batter_Side` / `Pitcher_Side` | L or R |
| `Pitch_Type` | Fastball, Offspeed, etc. |
| `Outcome` | Called Strike, Ball, Groundout, Double, etc. |
| `Quality_of_Contact` | **Target** — Ground Ball, Fly Ball, Line Drive, Pop Up |
| `Spray_Chart` | Pull, Oppo, Straight |
| `Runners` | Binary string encoding (e.g. `000`, `100`, `010`) |
| `Pitch_Location_X` / `Pitch_Location_Y` | Continuous coordinates |
| `Time_To_Plate_sec_w_Man_On_First` | Delivery time with runner on 1B |

---

## Stage 1 — Data Filtering

Filter the full dataset down to **contact rows only** — pitches where `Quality_of_Contact` is non-null.

Expected contact rate: ~30–40% of total pitches.

```python
import pandas as pd

df = pd.read_csv("season_pitches.csv")

# Keep only pitches that resulted in contact
contact_df = df[df["Quality_of_Contact"].notna()].copy()

print(f"Contact rows: {len(contact_df)} / {len(df)} total")
print(contact_df["Quality_of_Contact"].value_counts())
```

> **Note:** Line Drives will likely be the rarest class. Flag this early — class imbalance will affect model evaluation.

---

## Stage 2 — Feature Engineering

Three feature groups feed the model.

### 2a. Pitch context
- `Pitch_Location_X` — continuous, keep as-is
- `Pitch_Location_Y` — continuous, keep as-is
- `Pitch_Type` — one-hot encode

### 2b. Game state
- `Balls`, `Strikes`, `Outs`, `Inning` — already numeric, keep as-is
- `Runners` — parse the binary string into three separate columns

### 2c. Matchup
- `Batter_Side` — label encode (L=0, R=1)
- `Pitcher_Side` — label encode (L=0, R=1)

```python
from sklearn.preprocessing import LabelEncoder

# Parse runners string (e.g. "100" → runner_1b=1, runner_2b=0, runner_3b=0)
contact_df["runner_1b"] = contact_df["Runners"].str[0].astype(int)
contact_df["runner_2b"] = contact_df["Runners"].str[1].astype(int)
contact_df["runner_3b"] = contact_df["Runners"].str[2].astype(int)

# One-hot encode pitch type
pitch_dummies = pd.get_dummies(contact_df["Pitch_Type"], prefix="pitch")
contact_df = pd.concat([contact_df, pitch_dummies], axis=1)

# Label encode handedness
le = LabelEncoder()
contact_df["batter_side_enc"] = le.fit_transform(contact_df["Batter_Side"])
contact_df["pitcher_side_enc"] = le.fit_transform(contact_df["Pitcher_Side"])

# Final feature list
FEATURES = [
    "Pitch_Location_X", "Pitch_Location_Y",
    "Balls", "Strikes", "Outs", "Inning",
    "runner_1b", "runner_2b", "runner_3b",
    "batter_side_enc", "pitcher_side_enc"
] + [c for c in contact_df.columns if c.startswith("pitch_")]

TARGET = "Quality_of_Contact"

X = contact_df[FEATURES]
y = contact_df[TARGET]
```

---

## Stage 3 — Model Training

### Baseline — Random Forest

Train first as a sanity check. If Random Forest performs poorly, the features or data need revisiting before investing in XGBoost tuning.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print(classification_report(y_test, rf.predict(X_test)))
```

### Primary Model — XGBoost

XGBoost is preferred because:
- Handles class imbalance better than Random Forest
- Faster iteration on hyperparameter tuning
- Native SHAP integration for explainability (the portfolio differentiator)

```python
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# XGBoost requires numeric labels
target_enc = LabelEncoder()
y_enc = target_enc.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

xgb = XGBClassifier(
    objective="multi:softprob",
    num_class=4,
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42
)

xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
print(classification_report(y_test, xgb.predict(X_test),
      target_names=target_enc.classes_))
```

---

## Stage 4 — Evaluation

### Metrics to report

| Metric | Why it matters |
|---|---|
| Per-class F1 score | Accuracy is misleading with imbalanced classes |
| Confusion matrix | Shows which classes get confused (e.g. GB vs LD) |
| 5-fold cross-validation accuracy | Validates the model isn't overfit to one split |
| SHAP feature importance | The portfolio story — what actually drives contact type |

```python
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Confusion matrix
ConfusionMatrixDisplay.from_estimator(xgb, X_test, y_test,
    display_labels=target_enc.classes_)
plt.title("xContact — confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")

# SHAP values
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, feature_names=FEATURES)
```

> **Key insight to highlight:** If `Pitch_Location_Y` ranks as the top SHAP feature, you can say: "High pitches drive fly balls and pop-ups; low pitches drive ground balls — and my model learned this from the data rather than being told."

---

## Stage 5 — Streamlit Dashboard

### Layout

**Tab 1 — Strike zone viewer**
- Draw a strike zone grid (e.g. 5×5)
- Color each cell by the most predicted contact type for pitches in that zone
- Sidebar filters: `Pitch_Type`, `Batter_Side`, `Pitcher_Side`, `Count`
- Hover over any cell → show GB/FB/LD/PU probability breakdown

**Tab 2 — Pitcher/batter report card**
- Dropdown: select a pitcher or batter
- Show their personal contact quality distribution vs. league average
- Display top 3 SHAP factors driving their profile

### Running the dashboard

```bash
pip install streamlit xgboost shap pandas scikit-learn matplotlib
streamlit run dashboard.py
```

---

## Project Structure

```
xcontact/
├── data/
│   └── season_pitches.csv
├── models/
│   └── xgb_model.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── dashboard.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Portfolio Framing

When presenting this project, lead with three things:

1. **The problem:** "MLB front offices build models like this to determine which pitch locations and types generate weak contact. I built one for a real independent league dataset I collected myself."

2. **The technical story:** "I used XGBoost with SHAP explainability to not just predict contact type, but understand *why* — the top feature was pitch height, which aligns with what scouts already know anecdotally."

3. **The product:** "I wrapped it in an interactive Streamlit dashboard that functions as a real scouting tool — you can filter by pitcher, batter handedness, and count to see their contact quality tendencies."

---

## Other Project Ideas (Backlog)

| # | Project | Core idea |
|---|---|---|
| 1 | Pitch outcome predictor | Predict called strike / ball / contact / swing-miss from pitch type + location + count |
| 2 | Pitcher tendency profiler | Cluster pitch selection by count using K-Means → scouting card generator |
| 4 | Stolen base vulnerability | Use `Time_To_Plate` data to model which pitchers are high-risk for stolen bases |
| 5 | At-bat sequence recommender | Markov chain or lightweight RNN for next-pitch optimization |