# Hospital Readmission Risk Prediction (30-Day)

This project predicts whether a diabetic patient will be readmitted within 30 days using machine learning classification models.

## Problem Statement
Hospitals want to identify high-risk patients likely to be readmitted within 30 days, so they can improve care plans and reduce readmission rates.

## Dataset
- Source file: diabetic_data.csv
- Total records: 101,766
- Target column created: readmit_30
  - 1 = Readmitted within 30 days (<30)
  - 0 = Not readmitted within 30 days (NO or >30)

## Steps Performed
1. Loaded dataset and explored shape and head
2. Created target variable `readmit_30` from `readmitted`
3. Dropped unnecessary ID columns: encounter_id, patient_nbr
4. Checked missing values represented as '?'
5. Dropped high-missing columns: weight, payer_code, medical_specialty
6. Dropped original `readmitted` column
7. One-hot encoded categorical features using `pd.get_dummies()`
8. Train-test split with stratification
9. Trained and evaluated models:
   - Logistic Regression (class_weight='balanced')
   - Random Forest (class_weight='balanced')

## Model Evaluation
Metrics used:
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)
- ROC Curve (AUC)
- Precision–Recall Curve

## Key Results (Summary)
- Logistic Regression provides better recall for readmission class (1)
- Random Forest gives high overall accuracy but low recall for readmission class due to class imbalance

## How to Run
Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib
