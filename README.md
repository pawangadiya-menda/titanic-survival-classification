# 🚢 Titanic Survival Classification
**IIIT Hyderabad AI/ML Program — Mini Hackathon**

> Predicting passenger survival using ensemble Machine Learning models — built as part of the IIIT Hyderabad / TalentSprint AI & ML certification program.

---

## 🔗 Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eJ79SmkRGwS3rQtdNOJ7Q8lsc643i3oK#scrollTo=Xe5puM-Hrm1G)

---

## 📌 Problem Statement

Binary classification: predict whether a Titanic passenger **survived (1)** or **did not survive (0)** based on features like age, sex, passenger class, fare, cabin, and port of embarkation.

**Dataset:** 891 training rows · 418 test rows

---

## 🧠 Approach & Methodology

### Step 1 — Data Exploration
- Analyzed shape, dtypes, and missing value distribution
- Key findings: `Age` (177 missing), `Cabin` (687 missing), `Embarked` (2 missing)

### Step 2 — Train / Validation Split
- Split **before** preprocessing to prevent data leakage
- `train_test_split` with stratification on `Survived`

### Step 3 — Data Cleaning & Feature Engineering

| Feature | Treatment |
|---|---|
| `Age` | Random fill within [mean − std, mean + std] |
| `Cabin` | Converted to binary `Has_Cabin` flag |
| `Embarked` | Mode imputation |
| `Sex` | Label encoded (male=1, female=0) |
| `Fare` | Binned into categories |
| `Pclass`, `SibSp`, `Parch` | Used as-is |

### Step 4 — Model: VotingClassifier Ensemble
Combined 4 base classifiers using hard voting:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Step 5 — Test Set Preprocessing
Applied same transformations using **training statistics only** — no data leakage into test pipeline.

### Step 6 — Submission File
Final predictions exported as `submission.csv` for hackathon evaluation.

---

## 📊 Results

| Model | Validation Accuracy |
|---|---|
| Logistic Regression | 81.56% |
| Decision Tree | 81.56% |
| Random Forest | 80.45% |
| SVM | 81.01% |
| **VotingClassifier (Ensemble)** | **~82%** |

All individual models exceeded **80% accuracy** before ensembling.

---

## 🛠 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| Pandas, NumPy | Data manipulation |
| Scikit-learn | ML models, preprocessing, evaluation |
| Google Colab | Development & execution environment |

---

## 💡 Key Learnings

- **Ensemble models** reduce variance by combining multiple weak learners — VotingClassifier is the simplest form of model stacking
- **Data leakage prevention**: fitting scalers only on training data, then transforming validation/test separately
- **Feature engineering** (Cabin → binary flag, Fare binning) significantly improved model signal
- Understanding `fit_transform` vs `transform` — a critical distinction for production ML pipelines
- Running cells in correct order in Colab matters — session state is sequential

---

## 📁 Repository Structure

```
titanic-survival-classification/
├── README.md                         ← Project documentation (you are here)
└── Titanic_Hackathon.ipynb           ← Full notebook (open via Colab badge above)
```

---

## 👤 Author

**Pawan Kumar Gadiya**
Senior Product Manager | AI/ML Learner
IIIT Hyderabad × TalentSprint Executive Programme in AI & ML

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/pawangadiya)
[![GitHub](https://img.shields.io/badge/GitHub-pawangadiya--menda-black)](https://github.com/pawangadiya-menda)

---

*Part of a broader ML learning portfolio — also see [India District Literacy Prediction](https://github.com/pawangadiya-menda/india-district-literacy-prediction)*
