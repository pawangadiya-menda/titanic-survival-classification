# 🚢 Titanic Survival Classification

> **IIIT Hyderabad AI/ML Programme — Mini Hackathon**

A supervised machine learning project that predicts whether a Titanic passenger survived using demographic and travel-related features. The project compares multiple classifiers and combines them through a **VotingClassifier ensemble**.

## 🔗 Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pEDPgicSVZqB6eXkRy11iZTQxhhhXvAF)

## 🎯 Problem Statement

**Task:** Binary classification

Predict:

- `1` → Passenger survived
- `0` → Passenger did not survive

The model uses features including age, sex, passenger class, fare, cabin information and port of embarkation.

**Dataset:** 891 training rows and 418 test rows.

## 🧠 Machine Learning Pipeline

```text
Raw Titanic Data
      ↓
Exploratory Analysis
      ↓
Train / Validation Split
      ↓
Cleaning & Feature Engineering
      ↓
Model Training
      ↓
Model Comparison
      ↓
VotingClassifier Ensemble
      ↓
Predictions / Submission
```

### 1. Data Exploration

The dataset was inspected for shape, data types and missing values. Important missing-value areas included:

- `Age`
- `Cabin`
- `Embarked`

### 2. Train / Validation Split

The data was split before preprocessing to reduce the risk of data leakage, using stratification on the target variable.

### 3. Feature Engineering & Cleaning

| Feature | Treatment |
|---|---|
| `Age` | Random fill within a range based on mean and standard deviation |
| `Cabin` | Converted into a binary `Has_Cabin` feature |
| `Embarked` | Mode imputation |
| `Sex` | Label encoded |
| `Fare` | Binned into categories |
| `Pclass`, `SibSp`, `Parch` | Used as model features |

### 4. Model Comparison

The project compares:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

These models are then combined using a hard-voting `VotingClassifier`.

### 5. Test Pipeline

The same preprocessing logic is applied to unseen data using statistics learned from the training set to avoid leakage.

## 📊 Results

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 81.56% |
| Decision Tree | 81.56% |
| Random Forest | 80.45% |
| SVM | 81.01% |
| **VotingClassifier Ensemble** | **~82%** |

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Google Colab

## 🔍 Product / Decision-Making Lens

This project is also a useful exercise in model trade-offs:

- **Accuracy vs. interpretability:** a more complex ensemble may improve predictions while making the decision process harder to explain.
- **Data quality vs. model complexity:** feature engineering and leakage prevention can be as important as changing the algorithm.
- **Metrics depend on the use case:** accuracy is useful here for the hackathon task, but a production classification system may require precision, recall, F1 or cost-sensitive thresholds.

## 💡 Key Learnings

- Train/validation separation must happen before fitting preprocessing steps.
- Feature engineering can convert sparse or messy variables into more useful model signals.
- Ensembles combine different model behaviours, but improvement should be verified rather than assumed.
- `fit_transform()` and `transform()` play different roles in a leakage-safe ML pipeline.

## 📁 Repository

The complete notebook can be opened directly using the Google Colab link above.

## 🔗 Related Projects

- [📚 India District Literacy Prediction](https://github.com/pawangadiya-menda/india-district-literacy-prediction)
- [🧭 RAG, Machine Learning & AI Agents](https://github.com/pawangadiya-menda/rag-agents-learning)

## 👤 Author

**Pawan Kumar Gadiya**  
Senior Product Manager | AI/ML Learner

[GitHub](https://github.com/pawangadiya-menda) · [LinkedIn](https://www.linkedin.com/in/pawangadiya/)
