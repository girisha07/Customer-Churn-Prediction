# Customer-Churn-Prediction
Customer churn prediction using Python and Machine Learning

## Project Overview
Customer churn occurs when customers stop using a company's products or services. Predicting churn helps businesses identify customers who may leave and take proactive retention measures.

This project uses machine learning classification techniques to predict customer churn based on customer demographics, account information, internet services, contract type, and billing details.

## Objectives
- Analyze customer data and identify churn patterns.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Train and compare classification models.
- Optimize the classification threshold using validation data.
- Evaluate model performance using classification metrics.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab
- Joblib

## Dataset
**IBM Telco Customer Churn Dataset**

- Total records: 7,043
- Input features: 19
- Target variable: Churn
- Target classes: Yes and No

Dataset source: https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv

## Project Workflow
1. Data collection and loading
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature encoding and scaling
5. Train-test splitting
6. Logistic Regression model training
7. Random Forest model comparison
8. Classification threshold tuning
9. Final model evaluation
10. Model saving using Joblib

## Models Implemented
- Logistic Regression
- Random Forest Classifier

Logistic Regression performed better in the experiments conducted and was selected for the final model.

## Final Model Results

Selected model: Logistic Regression

Classification threshold: 0.40

| Metric | Test Result |
|---|---:|
| Accuracy | 77.71% |
| Precision (Churn) | 57% |
| Recall (Churn) | 67% |
| F1-score (Churn) | 61% |
| ROC-AUC | 0.8421 |

The threshold was selected based on validation performance, where 0.40 achieved the highest F1-score among the tested thresholds.

## Business Insights
- Month-to-month contracts were associated with higher churn.
- Longer customer tenure was associated with lower churn.
- Internet service type showed different associations with churn.
- The model can help businesses identify customers who may need retention attention.

These observations represent associations in the dataset and do not establish causation.

## Project Files
- `Customer_Churn_Classification.ipynb` – Complete notebook containing data analysis, preprocessing, model training and evaluation.
- `customer_churn_model.pkl` – Saved machine learning pipeline.

## How to Use
Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn joblib
```

Load the saved model:

```python
import joblib

model = joblib.load("customer_churn_model.pkl")
```

For new customer predictions, provide the 19 input features in the same format used during training. Apply the selected 0.40 probability threshold when converting churn probabilities into predictions.

## Conclusion
This project demonstrates an end-to-end customer churn classification workflow, including data preprocessing, model comparison, threshold optimization, evaluation and model persistence.

The results illustrate how machine learning can support customer retention analysis and business decision-making.

---

**Created as a Machine Learning portfolio project.**
