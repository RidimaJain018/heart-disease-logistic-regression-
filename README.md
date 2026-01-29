# heart-disease-logistic-regression-
Mini ML project: Heart disease prediction using logistic regression on Framingham dataset. 84.2% accuracy baseline with class imbalance analysis. Part of supervised learning learning journey.
# Heart Disease Prediction Using Logistic Regression

## Dataset

Source: [Framingham Heart Disease Dataset](https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression)

- Rows: 4,238 patient records
- Features: 15 clinical and demographic variables
- Target: `TenYearCHD` (binary classification: 0 = No CHD, 1 = CHD risk)

### Key Features
- Demographics: Age, Sex, Education
- Behavioral: Current Smoker, Cigarettes Per Day
- Medical History: BP Medications, Prevalent Stroke, Hypertension, Diabetes
- Clinical Measurements: Total Cholesterol, Systolic/Diastolic BP, BMI, Heart Rate, Glucose

##  Preprocessing

### Handling Missing Values
- Dropped: `education` column (105 NaNs, weak correlation with target: -0.054)
- Dropped Rows: `heartRate` (73 unique values, 1% missing rows removed)
- Imputed:
  - Binary features (`BPMeds`): Mode imputation
  - Continuous features (`totChol`, `BMI`, `glucose`, `cigsPerDay`): Median imputation

### Feature Scaling
Applied StandardScaler to normalize features with different ranges (e.g., cholesterol: 100-600, age: 32-70). Critical for logistic regression convergence.

## Model Training

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
```

