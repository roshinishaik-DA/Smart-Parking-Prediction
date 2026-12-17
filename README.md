# Smart Parking Availability & Congestion Prediction

## Project Overview
This project predicts future parking congestion levels (`Low`, `Medium`, `High`) and exact future parking occupancy (percentage, occupied cars, and free spaces) across 30 parking facilities using a two-stage Machine Learning pipeline.

## Business Objective
To help drivers and parking operators anticipate upcoming congestion levels and available parking spaces in advance, improving traffic flow and space utilization.

## Dataset Information
- **Dataset:** `dataset.csv` (Parking Birmingham Dataset)
- **Raw Records:** 35,717
- **Cleaned & Modeled Records:** 35,441 (after removing 216 duplicates, handling negative counts, and creating lag features)
- **Input Features:** `SystemCodeNumber`, `Capacity`, `Occupancy`, `LastUpdated` (plus engineered time, lag, and rolling features)
- **Target Variables:**
  - Stage 1 (Classification): `Target_Future_Congestion` (`Low` < 50%, `Medium` 50–79%, `High` >= 80%)
  - Stage 2 (Regression): `Target_Future_Occ_Pct` (next-interval occupancy percentage)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

## Project Workflow
1. Business Problem Understanding
2. Data Loading & Understanding
3. Data Cleaning
4. Exploratory Data Analysis (EDA)
5. Feature Engineering & Target Creation
6. Chronological Train-Test Splitting (80% Train / 20% Test)
7. Stage 1: Classification Model Building & Saving
8. Stage 2: Regression Using Stage 1 Predictions (`Pred_Congestion`)
9. Model Evaluation & Selection
10. Model Saving & Streamlit Deployment

## Machine Learning Models
### Stage 1: Classification (Congestion Level)
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- **XGBoost Classifier (Selected)** — Test Accuracy: `0.9563`, High-Congestion Recall: `0.9601`

### Stage 2: Regression (Future Occupancy %)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- **XGBoost Regressor (Selected)** — Test R²: `0.9577`, MAE: `2.5236%`, RMSE: `5.6182%`

## Evaluation Metrics
- **Classification:** Accuracy, Precision, Recall, F1 Score, Confusion Matrix, Classification Report
- **Regression:** R² Score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)

## Deployment
The selected models (`models/classification_model.pkl`, `models/regression_model.pkl`) and preprocessing artifacts (`models/preprocessing_objects.pkl`) are deployed using **Streamlit** (`app.py`), allowing users to enter parking facility details and receive instant next-interval congestion and occupancy predictions.

## Author
Shaik Roshini
