"""
Customer Purchase Prediction – Streamlit Dashboard
===================================================
Real-time predictions, model comparison, feature insights,
and dataset exploration — all in one place.
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Purchase Predictor",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #888;
        margin-top: -0.5rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
        border: 1px solid #667eea44;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card h3 {
        margin: 0;
        font-size: 2rem;
        color: #667eea;
    }
    .metric-card p {
        margin: 0;
        color: #666;
        font-size: 0.9rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin-top: 1rem;
    }
    .pred-yes {
        background: linear-gradient(135deg, #00b09b33, #96c93d33);
        border: 2px solid #00b09b;
    }
    .pred-no {
        background: linear-gradient(135deg, #eb344533, #f5af1933);
        border: 2px solid #eb3445;
    }
</style>
""", unsafe_allow_html=True)

# ── Helper: load artefacts ────────────────────────────────────────────
MODEL_DIR = "models"
DATA_PATH = "data/customer_data.csv"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


def artefacts_exist():
    return all(
        os.path.exists(p)
        for p in [
            os.path.join(MODEL_DIR, "best_model.pkl"),
            os.path.join(MODEL_DIR, "scaler.pkl"),
            os.path.join(MODEL_DIR, "results.json"),
            os.path.join(MODEL_DIR, "feature_cols.json"),
            DATA_PATH,
        ]
    )


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/shopping-cart.png", width=72)
    st.markdown("## Navigation")
    page = st.radio(
        "Go to",
        ["🔮 Predict", "📊 Model Comparison", "🔍 Feature Insights", "📁 Dataset Explorer"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        "**Built with** Streamlit, scikit-learn, Plotly\n\n"
        "© 2026 Customer Purchase Predictor"
    )

# ── Guard: check artefacts ────────────────────────────────────────────
if not artefacts_exist():
    st.error(
        "Model artefacts not found. Please run:\n\n"
        "```bash\npython generate_dataset.py\npython train_model.py\n```"
    )
    st.stop()

# ── Load artefacts ────────────────────────────────────────────────────
best_model = load_model(os.path.join(MODEL_DIR, "best_model.pkl"))
scaler = load_model(os.path.join(MODEL_DIR, "scaler.pkl"))
results = load_json(os.path.join(MODEL_DIR, "results.json"))
feature_cols = load_json(os.path.join(MODEL_DIR, "feature_cols.json"))
df = load_data()

# Load individual models for comparison
model_files = {
    "Random Forest": "random_forest.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "KNN": "knn.pkl",
}
trained_models = {}
for name, fname in model_files.items():
    p = os.path.join(MODEL_DIR, fname)
    if os.path.exists(p):
        trained_models[name] = load_model(p)

# ======================================================================
#  PAGE: PREDICT
# ======================================================================
if page == "🔮 Predict":
    st.markdown('<p class="main-header">Customer Purchase Predictor</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Enter customer details to predict purchase likelihood in real time</p>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 👤 Demographics")
        age = st.slider("Age", 18, 70, 35)
        gender = st.selectbox("Gender", ["Female", "Male"])
        annual_income = st.number_input(
            "Annual Income ($)", min_value=15000, max_value=150000, value=55000, step=1000
        )

    with col2:
        st.markdown("#### 🛍️ Behaviour")
        spending_score = st.slider("Spending Score (1-100)", 1, 100, 50)
        membership_years = st.slider("Membership Years", 0, 15, 3)
        purchase_frequency = st.slider("Purchase Frequency (per year)", 1, 50, 12)
        avg_cart_value = st.number_input(
            "Avg Cart Value ($)", min_value=10.0, max_value=300.0, value=75.0, step=5.0
        )

    with col3:
        st.markdown("#### 📱 Engagement")
        discount_sensitivity = st.slider("Discount Sensitivity", 0.0, 1.0, 0.5, step=0.01)
        online_activity = st.slider("Online Activity Score (1-100)", 1, 100, 50)
        customer_satisfaction = st.slider("Customer Satisfaction (1-5)", 1, 5, 3)

    st.divider()

    # Assemble input
    gender_val = 1 if gender == "Male" else 0
    input_data = np.array(
        [[age, gender_val, annual_income, spending_score, membership_years,
          purchase_frequency, avg_cart_value, discount_sensitivity,
          online_activity, customer_satisfaction]]
    )
    input_scaled = scaler.transform(input_data)

    if st.button("🚀  Predict Purchase", use_container_width=True, type="primary"):
        prediction = best_model.predict(input_scaled)[0]
        proba = best_model.predict_proba(input_scaled)[0]

        col_r1, col_r2 = st.columns([1, 1])

        with col_r1:
            if prediction == 1:
                st.markdown(
                    '<div class="prediction-box pred-yes">'
                    '<h2 style="color:#00b09b;">✅ Likely to Purchase</h2>'
                    f'<p style="font-size:1.2rem;">Confidence: <b>{proba[1]*100:.1f}%</b></p>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="prediction-box pred-no">'
                    '<h2 style="color:#eb3445;">❌ Unlikely to Purchase</h2>'
                    f'<p style="font-size:1.2rem;">Confidence: <b>{proba[0]*100:.1f}%</b></p>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        with col_r2:
            fig = go.Figure(
                go.Pie(
                    labels=["No Purchase", "Purchase"],
                    values=[proba[0], proba[1]],
                    hole=0.55,
                    marker_colors=["#eb3445", "#00b09b"],
                    textinfo="percent",
                    textfont_size=16,
                )
            )
            fig.update_layout(
                title="Prediction Probability",
                height=300,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Show all model predictions
        st.markdown("#### All Model Predictions")
        pred_rows = []
        for name, model in trained_models.items():
            p = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0] if hasattr(model, "predict_proba") else [None, None]
            pred_rows.append({
                "Model": name,
                "Prediction": "✅ Purchase" if p == 1 else "❌ No Purchase",
                "Confidence": f"{max(prob)*100:.1f}%" if prob[0] is not None else "N/A",
            })
        st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)

# ======================================================================
#  PAGE: MODEL COMPARISON
# ======================================================================
elif page == "📊 Model Comparison":
    st.markdown('<p class="main-header">Model Performance Comparison</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Side-by-side evaluation of Random Forest, Logistic Regression, and KNN</p>',
        unsafe_allow_html=True,
    )

    # Metric cards
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    cols = st.columns(len(results))
    for i, (name, metrics) in enumerate(results.items()):
        with cols[i]:
            badge = " 🏆" if name == best_name else ""
            st.markdown(
                f'<div class="metric-card">'
                f"<p><b>{name}{badge}</b></p>"
                f'<h3>{metrics["accuracy"]*100:.1f}%</h3>'
                f"<p>Accuracy</p></div>",
                unsafe_allow_html=True,
            )
    st.markdown("")

    # Detailed metrics table
    st.markdown("### Detailed Metrics")
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(metrics_df.style.format({
        "accuracy": "{:.2%}",
        "precision": "{:.2%}",
        "recall": "{:.2%}",
        "f1_score": "{:.2%}",
        "roc_auc": "{:.4f}",
        "cv_mean": "{:.2%}",
        "cv_std": "{:.4f}",
    }), use_container_width=True, hide_index=True)

    # Bar chart comparison
    st.markdown("### Visual Comparison")
    metric_choice = st.selectbox(
        "Select metric",
        ["accuracy", "precision", "recall", "f1_score", "roc_auc", "cv_mean"],
    )
    bar_df = pd.DataFrame([
        {"Model": k, metric_choice: v[metric_choice]}
        for k, v in results.items()
        if v[metric_choice] is not None
    ])
    fig = px.bar(
        bar_df, x="Model", y=metric_choice,
        color="Model",
        color_discrete_sequence=["#667eea", "#764ba2", "#f093fb"],
        text_auto=".3f",
    )
    fig.update_layout(
        yaxis_title=metric_choice.replace("_", " ").title(),
        showlegend=False,
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Confusion matrices from saved plots
    st.markdown("### Confusion Matrices")
    cm_cols = st.columns(3)
    for i, name in enumerate(results.keys()):
        fname = f"plots/cm_{name.lower().replace(' ', '_')}.png"
        with cm_cols[i]:
            if os.path.exists(fname):
                st.image(fname, caption=name, use_container_width=True)

    # ROC curve
    roc_path = "plots/roc_curves.png"
    if os.path.exists(roc_path):
        st.markdown("### ROC Curves")
        st.image(roc_path, use_container_width=True)

# ======================================================================
#  PAGE: FEATURE INSIGHTS
# ======================================================================
elif page == "🔍 Feature Insights":
    st.markdown('<p class="main-header">Feature Insights & Key Growth Drivers</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Understand which features drive purchase decisions</p>',
        unsafe_allow_html=True,
    )

    # Feature importance
    rf_model = trained_models.get("Random Forest", best_model)
    importances = rf_model.feature_importances_
    feat_imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)

    fig = px.bar(
        feat_imp, x="Importance", y="Feature", orientation="h",
        color="Importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        title="Random Forest Feature Importance",
        height=450,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Key insight cards
    top_features = feat_imp.head(3)["Feature"].tolist()
    st.markdown("### 🔑 Key Growth Drivers")
    insight_cols = st.columns(3)
    emojis = ["💰", "🎯", "📊"]
    descriptions = {
        "AnnualIncome": "Higher income customers show significantly higher purchase rates. Target premium segments.",
        "SpendingScore": "Customers with high spending scores are strong purchase candidates. Increase engagement.",
        "OnlineActivityScore": "Digitally active customers convert better. Invest in online channels.",
        "PurchaseFrequency": "Frequent buyers are most likely to purchase again. Implement loyalty programs.",
        "CustomerSatisfaction": "Satisfied customers drive repeat purchases. Focus on customer experience.",
        "AvgCartValue": "Higher average cart values correlate with purchase likelihood. Upsell opportunities exist.",
        "MembershipYears": "Long-term members show higher loyalty. Retain through exclusive benefits.",
        "DiscountSensitivity": "Discount-responsive customers can be activated with targeted promotions.",
        "Age": "Age demographics influence purchase patterns. Tailor marketing by age group.",
        "Gender": "Gender-based preferences can guide product recommendations.",
    }
    for i, feat in enumerate(top_features):
        with insight_cols[i]:
            st.markdown(
                f"**{emojis[i]} {feat}**\n\n"
                f"{descriptions.get(feat, 'Important predictor of purchase behaviour.')}"
            )

    st.divider()

    # Correlation heatmap
    st.markdown("### Correlation Heatmap")
    corr = df.corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
    )
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    # Feature distributions by purchase
    st.markdown("### Feature Distributions by Purchase Status")
    sel_feat = st.selectbox("Select feature", feature_cols)
    fig = px.histogram(
        df, x=sel_feat, color="PurchaseMade",
        barmode="overlay", nbins=40,
        color_discrete_map={0: "#eb3445", 1: "#00b09b"},
        labels={"PurchaseMade": "Purchase Made"},
        opacity=0.7,
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ======================================================================
#  PAGE: DATASET EXPLORER
# ======================================================================
elif page == "📁 Dataset Explorer":
    st.markdown('<p class="main-header">Dataset Explorer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Browse, filter, and visualise the customer dataset</p>',
        unsafe_allow_html=True,
    )

    # Summary stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Features", len(feature_cols))
    col3.metric("Purchasers", f"{df['PurchaseMade'].sum():,}")
    col4.metric("Purchase Rate", f"{df['PurchaseMade'].mean()*100:.1f}%")

    st.divider()

    # Filters
    st.markdown("### Filters")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        age_range = st.slider("Age Range", int(df.Age.min()), int(df.Age.max()),
                              (int(df.Age.min()), int(df.Age.max())))
    with fc2:
        income_range = st.slider("Income Range ($)",
                                 int(df.AnnualIncome.min()), int(df.AnnualIncome.max()),
                                 (int(df.AnnualIncome.min()), int(df.AnnualIncome.max())),
                                 step=1000)
    with fc3:
        purchase_filter = st.selectbox("Purchase Status", ["All", "Purchased", "Not Purchased"])

    filtered = df[
        (df.Age >= age_range[0]) & (df.Age <= age_range[1]) &
        (df.AnnualIncome >= income_range[0]) & (df.AnnualIncome <= income_range[1])
    ]
    if purchase_filter == "Purchased":
        filtered = filtered[filtered.PurchaseMade == 1]
    elif purchase_filter == "Not Purchased":
        filtered = filtered[filtered.PurchaseMade == 0]

    st.markdown(f"**Showing {len(filtered):,} of {len(df):,} records**")
    st.dataframe(filtered, use_container_width=True, height=400, hide_index=True)

    st.divider()

    # Quick charts
    st.markdown("### Quick Visualisations")
    vc1, vc2 = st.columns(2)

    with vc1:
        fig = px.scatter(
            filtered, x="AnnualIncome", y="SpendingScore",
            color="PurchaseMade",
            color_discrete_map={0: "#eb3445", 1: "#00b09b"},
            opacity=0.6,
            title="Income vs Spending Score",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with vc2:
        fig = px.box(
            filtered, x="PurchaseMade", y="AnnualIncome",
            color="PurchaseMade",
            color_discrete_map={0: "#eb3445", 1: "#00b09b"},
            title="Income Distribution by Purchase Status",
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Descriptive stats
    with st.expander("📈 Descriptive Statistics"):
        st.dataframe(filtered.describe().T.round(2), use_container_width=True)
