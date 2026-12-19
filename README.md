# Customer Churn Prediction

An end-to-end machine learning notebook predicting telecom customer churn using a **Random Forest Classifier** on **7,043 customer records** across **21 features**.

![Python](https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)

---

## Dataset

- **File:** `customer_churn_dataset.csv`
- **Size:** `7,043` rows × `21` columns
- **Features:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- **Target:** `Churn` (binary: Yes / No)

---

## Workflow

1. Data loading and exploratory data analysis (`pandas`, `numpy`, `matplotlib`, `seaborn`)
2. Data cleaning & target encoding
3. Categorical feature encoding
4. Train-test split (`1,409` test samples) & feature scaling
5. Model training with `RandomForestClassifier(random_state=42)`
6. Evaluation via accuracy, classification report, and confusion matrix

---

## Results (Test Set — 1,409 Samples)

- **Overall Accuracy:** **79.63%**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 (No Churn)** | 0.83 | 0.91 | 0.87 | 1,036 |
| **1 (Churn)** | 0.66 | 0.47 | 0.55 | 373 |
| **Weighted Avg** | 0.78 | 0.80 | 0.78 | 1,409 |

**Confusion Matrix:**

| | Predicted: No Churn | Predicted: Churn |
| :--- | :---: | :---: |
| **Actual: No Churn** | 946 | 90 |
| **Actual: Churn** | 197 | 176 |

---

## Getting Started

```bash
git clone https://github.com/Methun-21/Customer_churn_prediction.git
cd Customer_churn_prediction
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Customer_churn_predictio..ipynb
```

---

## Future Improvements

- Handle class imbalance (e.g., SMOTE, `class_weight="balanced"`, threshold tuning) to boost Churn recall.
- Compare against XGBoost, LightGBM, and Logistic Regression with cross-validation.
- Rename notebook file to `customer_churn_prediction.ipynb` for cleanliness.

---

## Author

**Methunraj A** — [GitHub](https://github.com/Methun-21) · [LinkedIn](https://www.linkedin.com/in/methunraj-a-6a5aa932a/)
