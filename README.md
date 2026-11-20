# Online Shoppers Purchasing Intention

---

## 1. Project Overview

This project is developed as part of the **Data Analysis and Machine Learning** (*Analyse de données et Apprentissage Automatique*) course at **IMT Atlantique**.

The objective is to build an end-to-end Machine Learning pipeline to predict whether an online shopping session will end with a purchase (`Revenue = TRUE`) or not (`Revenue = FALSE`), based on user browsing behavior, session metrics, and technical/temporal attributes.

### Problem Framing

- **Learning Type:** Supervised Learning
- **Task:** Binary Classification (predicting the boolean target `Revenue`)
- **Learning Mode:** Batch Learning
- **Business Value:** Identifying high-intent visitors enables e-commerce platforms to optimize conversion rates, personalize marketing interventions, and reduce cart abandonment.

---

## 2. Dataset Description

The project uses the **Online Shoppers Purchasing Intention** dataset (`online_shoppers_intention.csv`), originally sourced from the UCI Machine Learning Repository. It contains **18 columns** describing unique user sessions on an e-commerce website over a 1-year period.

### Features (17)

- **Numerical Features (10):**
  - **Page counts & durations:** `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`
  - **Google Analytics metrics:** `BounceRates`, `ExitRates`, `PageValues`
  - **Temporal proximity:** `SpecialDay` (closeness of the visit to a special day, e.g., Mother's Day, ranging from `0` to `1`)

- **Categorical & Boolean Features (7):**
  - **Temporal:** `Month`, `Weekend` (`TRUE` / `FALSE`)
  - **User & technical profile:** `VisitorType` (`Returning_Visitor`, `New_Visitor`, `Other`), `OperatingSystems`, `Browser`, `Region`, `TrafficType`

### Target Variable (1)

- **`Revenue`** *(Binary / Boolean)*: Indicates whether the user's session ended with a purchase (`TRUE`) or not (`FALSE`).
  - This frames our problem as a **supervised binary classification** task.
  - Because most e-shopping sessions do not result in a purchase, the target is **imbalanced**. Therefore, we focus on metrics such as **Precision, Recall, F1-score, and Precision-Recall (PR) curves** rather than relying solely on Accuracy.

---

## 3. Tech Stack & Tools

The project is implemented in **Python 3** using industry-standard Data Science and Machine Learning libraries:

- **Environment & Version Control:** Jupyter Notebook, Visual Studio Code (or Google Colab), Git / GitHub
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Preprocessing:** `scikit-learn` (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `SimpleImputer`, `StratifiedShuffleSplit`, `cross_validate`, `GridSearchCV`, `RandomizedSearchCV`)
- **Model Serialization:** `joblib`

---

## 4. End-to-End Methodology

Following the course's structured Machine Learning workflow, the project is organized into six stages:

1. **Data Acquisition & Exploratory Data Analysis (EDA)**
   - Inspecting data types, missing values, summary statistics, and feature distributions (histograms, boxplots).
   - Analyzing target class distribution (checking for class imbalance in `Revenue`) and feature correlations.

2. **Train / Test Splitting**
   - Using `StratifiedShuffleSplit` (or `train_test_split(..., stratify=y)`) to preserve the class ratio of `Revenue` across training and test sets and avoid data snooping bias.

3. **Data Preprocessing & Feature Engineering**
   - Building a reproducible Scikit-Learn `ColumnTransformer` pipeline:
     - **Numerical features:** Imputation (if needed) and feature scaling (`StandardScaler`) for scale-sensitive models.
     - **Categorical features:** Encoding with `OneHotEncoder(handle_unknown="ignore")`.
   - Exploring domain-specific feature combinations (e.g., total session duration, average time per product page).

4. **Model Selection & Cross-Validation**
   - Establishing a baseline using `DummyClassifier`.
   - Training and comparing diverse classification algorithms via stratified *k*-fold cross-validation:
     - **Linear Models:** `LogisticRegression`, `SGDClassifier`
     - **Instance-Based:** `KNeighborsClassifier`
     - **Tree-Based & Ensembles:** `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `VotingClassifier` / `StackingClassifier`

5. **Performance Evaluation & Error Analysis**
   - Going beyond simple Accuracy to handle class imbalance using:
     - **Confusion Matrix**
     - **Precision, Recall, and F1-score**
     - **Precision-Recall (PR) Curve** and **ROC-AUC Score**
   - Inspecting feature importances (MDI and `permutation_importance`) and analyzing misclassified sessions.

6. **Hyperparameter Tuning & Final Evaluation**
   - Fine-tuning the best-performing models using `GridSearchCV` / `RandomizedSearchCV`.
   - Evaluating the final locked-in pipeline on the held-out test set and saving the trained model with `joblib`.

---

## 5. Project Structure

```text
├── data/
│   └── online_shoppers_intention.csv   # Raw dataset
├── notebooks/
│   └── 01_end_to_end_ml_project.ipynb  # Main exploration, modeling, and evaluation notebook
├── models/
│   └── best_model.pkl                  # Serialized final pipeline (joblib)
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## 6. Getting Started

### Prerequisites

Make sure you have **Python 3.9+** installed. You can install the required dependencies using:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Loading the Dataset

```python
import pandas as pd

# Load the comma-separated CSV file
df = pd.read_csv("data/online_shoppers_intention.csv")
df.head()
```
