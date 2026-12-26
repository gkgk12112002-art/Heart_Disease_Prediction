# Heart Disease Prediction Using Machine Learning

Predicts whether a patient is likely to have heart disease from clinical data.


## 🌐 Live Demo

Try the deployed application:

[Heart Disease Prediction – Live App](https://heartdiseasepredictiongit-yktcfhebqmdiwy98fjdygj.streamlit.app/)

## Dataset

- Total records: 180
- Total columns: 15
- Input files: `values.csv` and `labels.csv`
- The two files were merged using `patient_id`.
- Target: Binary classification (0 = No Disease, 1 = Heart Disease)

## Approach

1. Data loading and merging
2. Data cleaning and exploratory data analysis
3. Feature preprocessing and StandardScaler
4. Train-test split
5. Model comparison
6. Hyperparameter tuning using GridSearchCV
7. Model evaluation and prediction

## Model Comparison

| Model | Accuracy |
|---|---:|
| Logistic Regression | 83.33% |
| Decision Tree | 77.78% |
| Random Forest | 86.11% |
| Support Vector Machine | 86.11% |

## Final Model – Optimized Logistic Regression

- Accuracy: 83.33%
- Precision (class 1): 89%
- Recall (class 1): 80%
- F1-score (class 1): 84%

### Why Logistic Regression?

Although Random Forest and SVM achieved higher baseline accuracy, Logistic Regression was selected for its interpretability, simplicity, and lower computational complexity.

Hyperparameter tuning used class balancing and the `liblinear` solver.


## Run Locally

1. Clone the repository:

   git clone https://github.com/gkgk12112002-art/Heart_Disease_Prediction.git

2. Navigate to the project folder:

   cd Heart_Disease_Prediction

3. Install dependencies:

   pip install -r requirements.txt

4. Run the Streamlit application:

   streamlit run app.py

## Limitations

- Relatively small dataset (180 records).
- Results may not generalize to larger patient populations.
- The model is intended for educational purposes only and must not be used for medical diagnosis.
