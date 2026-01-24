# 🚢 Titanic Survival Prediction with Logistic Regression

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

A machine learning project that predicts the survival of passengers on the Titanic using **Logistic Regression**. This project demonstrates a complete end-to-end data science workflow, including data preprocessing, feature engineering pipelines, model training, and comprehensive evaluation.

## 📊 Project Overview

The goal of this project is to analyze the famous Titanic dataset and build a binary classification model to predict whether a passenger survived (1) or not (0).

**Key methodologies used:**
* **Pipeline Architecture:** Prevents data leakage by encapsulating preprocessing and modeling.
* **Feature Engineering:** Handling missing values and encoding categorical variables dynamically.
* **Model Evaluation:** Using ROC-AUC, Confusion Matrix, and Learning Curves to assess performance.

## 🛠️ Technologies & Libraries

* **Python 3.x**
* **Pandas & NumPy:** Data manipulation and linear algebra.
* **Scikit-Learn:** Machine learning pipelines, models, and metrics.
* **Matplotlib & Seaborn:** Data visualization.

## ⚙️ Data Preprocessing Pipeline

The project uses `sklearn.pipeline.Pipeline` to streamline the process:

1.  **Numerical Features (`Age`, `Fare`, `SibSp`, `Parch`):**
    * Imputation: Median strategy.
    * Scaling: `StandardScaler` (Critical for Logistic Regression).
2.  **Categorical Features (`Pclass`, `Sex`, `Embarked`):**
    * Imputation: Most frequent value.
    * Encoding: `OneHotEncoder` (dropping the first category to avoid multicollinearity).

## 📈 Model Performance

The Logistic Regression model was evaluated on a test set (20% split).

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **~80-83%** |
| **ROC AUC** | **High Discriminative Ability** |

### Visualizations Generated
The script automatically generates and saves the following plots to analyze the model:
* `confusion_matrix.png`: Breaks down True Positives, False Positives, etc.
* `roc_curve.png`: Shows the trade-off between sensitivity and specificity.
* `feature_importance.png`: Visualizes which features (e.g., *Sex_male*, *Pclass_3*) had the most impact on survival.
* `learning_curve.png`: Diagnostics for overfitting/underfitting.

## 🚀 How to Run

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/yourusername/titanic-logistic-regression.git](https://github.com/yourusername/titanic-logistic-regression.git)
    cd titanic-logistic-regression
    ```

2.  **Install Requirements**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare the Data**
    Ensure the `Titanic-Dataset.csv` file is present in the root directory.

4.  **Run the Script**
    ```bash
    python LogisticRegression.py
    ```

## 📂 Project Structure

```text
├── LogisticRegression.py   # Main script (Preprocessing, Training, Evaluation)
├── Titanic-Dataset.csv     # Dataset file (Input)
├── requirements.txt        # Dependencies
├── README.md               # Project documentation
└── /plots                  # Generated visualization images
