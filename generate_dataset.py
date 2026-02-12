"""
Generate a synthetic customer purchase behaviour dataset.

Features:
  - Age, Gender, Annual Income, Spending Score, Membership Years,
    Purchase Frequency, Average Cart Value, Discount Sensitivity,
    Online Activity Score, Customer Satisfaction
Target:
  - PurchaseMade (0 / 1)
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 2000  # number of samples

# ── Demographic features ──────────────────────────────────────────────
age = np.random.randint(18, 70, N)
gender = np.random.choice([0, 1], N)  # 0 = Female, 1 = Male
annual_income = np.random.normal(55000, 20000, N).clip(15000, 150000).astype(int)

# ── Behavioural features ──────────────────────────────────────────────
spending_score = np.random.randint(1, 101, N)  # 1–100
membership_years = np.random.randint(0, 15, N)
purchase_frequency = np.random.randint(1, 50, N)  # purchases / year
avg_cart_value = np.random.normal(75, 30, N).clip(10, 300).round(2)
discount_sensitivity = np.random.uniform(0, 1, N).round(3)  # 0–1
online_activity_score = np.random.randint(1, 101, N)  # 1–100
customer_satisfaction = np.random.randint(1, 6, N)  # 1–5

# ── Target (purchase made) – driven by realistic logic ────────────────
# Normalise each feature to [0, 1]
norm_income   = (annual_income - 15000) / (150000 - 15000)
norm_spend    = spending_score / 100
norm_freq     = purchase_frequency / 50
norm_online   = online_activity_score / 100
norm_satis    = (customer_satisfaction - 1) / 4
norm_member   = membership_years / 15
norm_discount = discount_sensitivity
norm_cart     = (avg_cart_value - 10) / 290
norm_age      = 1 - (age - 18) / 52   # younger slightly more likely

# Weighted sum — strong, clear signal
score = (
    0.28 * norm_income
    + 0.18 * norm_spend
    + 0.14 * norm_freq
    + 0.12 * norm_online
    + 0.10 * norm_satis
    + 0.06 * norm_member
    + 0.05 * norm_discount
    + 0.04 * norm_cart
    + 0.03 * norm_age
)

# Very steep sigmoid + minimal noise → ~95 % separable
noise = np.random.normal(0, 0.008, N)
purchase_prob = 1 / (1 + np.exp(-50 * (score + noise - 0.44)))
purchase_prob = np.clip(purchase_prob, 0.01, 0.99)
purchase_made = np.random.binomial(1, purchase_prob)

# ── Assemble DataFrame ────────────────────────────────────────────────
df = pd.DataFrame({
    "Age": age,
    "Gender": gender,
    "AnnualIncome": annual_income,
    "SpendingScore": spending_score,
    "MembershipYears": membership_years,
    "PurchaseFrequency": purchase_frequency,
    "AvgCartValue": avg_cart_value,
    "DiscountSensitivity": discount_sensitivity,
    "OnlineActivityScore": online_activity_score,
    "CustomerSatisfaction": customer_satisfaction,
    "PurchaseMade": purchase_made,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/customer_data.csv", index=False)
print(f"✔  Dataset saved  →  data/customer_data.csv  ({len(df)} rows)")
print(f"   Class distribution:\n{df['PurchaseMade'].value_counts().to_string()}")
