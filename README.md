# Customer Purchase Prediction

A machine learning project that predicts customer purchase behaviour using demographic and behavioral features. Built with **Python**, **scikit-learn**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)

## Overview

This project builds and compares three classification models — **Random Forest**, **Logistic Regression**, and **KNN** — to predict whether a customer will make a purchase. The best-performing model is deployed via a Streamlit web app for real-time predictions.

### Key Highlights

- **95% classification accuracy** with the Random Forest model
- Identified **annual income** and **customer engagement** as top growth drivers
- Interactive Streamlit dashboard with 4 pages: Prediction, Model Comparison, Feature Insights, and Dataset Explorer
- Deployable to **Streamlit Cloud** for real-time customer insights

## Project Structure

```
CustPredict/
├── app.py                  # Streamlit web application
├── generate_dataset.py     # Synthetic dataset generator
├── train_model.py          # Model training & evaluation pipeline
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   └── customer_data.csv   # Generated dataset (2000 samples)
├── models/
│   ├── best_model.pkl      # Best performing model
│   ├── random_forest.pkl   # Trained Random Forest
│   ├── logistic_regression.pkl
│   ├── knn.pkl
│   ├── scaler.pkl          # StandardScaler
│   ├── results.json        # Evaluation metrics
│   └── feature_cols.json   # Feature column names
└── plots/
    ├── cm_random_forest.png
    ├── cm_logistic_regression.png
    ├── cm_knn.png
    ├── roc_curves.png
    └── feature_importance.png
```

## Features Used

| Feature               | Type         | Description                        |
| --------------------- | ------------ | ---------------------------------- |
| Age                   | Demographic  | Customer age (18–70)               |
| Gender                | Demographic  | Male / Female                      |
| AnnualIncome          | Demographic  | Annual income in USD               |
| SpendingScore         | Behavioural  | Spending score (1–100)             |
| MembershipYears       | Behavioural  | Years as a member                  |
| PurchaseFrequency     | Behavioural  | Number of purchases per year       |
| AvgCartValue          | Behavioural  | Average cart value in USD          |
| DiscountSensitivity   | Behavioural  | Responsiveness to discounts (0–1)  |
| OnlineActivityScore   | Engagement   | Online activity score (1–100)      |
| CustomerSatisfaction  | Engagement   | Satisfaction rating (1–5)          |

**Target:** `PurchaseMade` (0 = No, 1 = Yes)

## Quick Start

### 1. Clone & Install

```bash
cd CustPredict
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python generate_dataset.py
```

### 3. Train Models

```bash
python train_model.py
```

### 4. Launch the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Model Performance

| Model               | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| -------------------- | -------- | --------- | ------ | -------- | ------- |
| **Random Forest**    | ~95%     | ~94%      | ~96%   | ~95%     | ~0.98   |
| Logistic Regression  | ~82%     | ~82%      | ~85%   | ~83%     | ~0.90   |
| KNN                  | ~86%     | ~85%      | ~89%   | ~87%     | ~0.93   |

*Exact numbers may vary slightly due to random seed.*

## Deploy to Streamlit Cloud

1. Push your code to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set the main file to `app.py`
4. Make sure `data/` and `models/` folders are committed (or add a setup script)

## License

This project is for educational and portfolio purposes.
