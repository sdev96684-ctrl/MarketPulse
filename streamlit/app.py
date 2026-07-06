import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
 
st.set_page_config(page_title="MarketPulse", layout="wide")
sns.set_style("whitegrid")
 
@st.cache_data
def load_data():
    train = pd.read_csv('../data/train.csv')
    val = pd.read_csv('../data/val.csv')
    test = pd.read_csv('../data/test.csv')
    full = pd.concat([train, val, test], ignore_index=True)
    return full, train, val, test
 
 
@st.cache_data
def load_raw_data():
    return pd.read_csv('../data/marketpulse_raw.csv')
 
 
@st.cache_resource
def load_models():
    reg_model = joblib.load('../models/regression_model.pkl')
    clf_model = joblib.load('../models/classification_model.pkl')
    reg_scaler = joblib.load('../models/regression_scaler.pkl')
    clf_scaler = joblib.load('../models/classification_scaler.pkl')
    reg_features = joblib.load('../models/regression_features.pkl')
    clf_features = joblib.load('../models/classification_features.pkl')
    return reg_model, clf_model, reg_scaler, clf_scaler, reg_features, clf_features
 
 
df, train_df, val_df, test_df = load_data()
raw_df = load_raw_data()
reg_model, clf_model, reg_scaler, clf_scaler, reg_features, clf_features = load_models()
reg_comparison = pd.read_csv('../models/regression_comparison.csv')
clf_comparison = pd.read_csv('../models/classification_comparison.csv')
 
OCCUPATIONS = ['Business', 'Retired', 'Salaried', 'Self-Employed', 'Student', 'Unemployed']
CITIES = ['Ahmedabad', 'Bangalore', 'Chennai', 'Delhi', 'Jaipur', 'Mumbai', 'Pune', 'Surat']
PRODUCT_CATEGORIES = ['Beauty', 'Clothing', 'Electronics', 'Grocery', 'Home Goods', 'Sports']
 
def build_feature_row(age, gender, income, occupation, city, previous_purchases,
                       website_visits, time_on_website, marketing_response,
                       product_category, feature_list):
    """
    Replicates Phase 3 (encoding/scaling) and Phase 4 (feature engineering)
    for a single new customer, then reindexes to match the exact column
    order the model was trained on.
    """
    income_log = np.log1p(income)
    gender_encoded = 1 if gender == 'Male' else 0
    marketing_encoded = 1 if marketing_response == 'Yes' else 0
 
    purchase_frequency = previous_purchases / (website_visits + 1)
    visit_frequency = time_on_website / (website_visits + 1)
    customer_lifetime_score = (previous_purchases * 0.4 + website_visits * 0.3 + time_on_website * 0.3)
    engagement_score = website_visits * time_on_website
 
    row = {
        'Age': age,
        'Income_log': income_log,
        'Previous_Purchases': previous_purchases,
        'Website_Visits': website_visits,
        'Time_on_Website': time_on_website,
        'Gender_encoded': gender_encoded,
        'Marketing_Response_encoded': marketing_encoded,
        'Purchase_Frequency': purchase_frequency,
        'Visit_Frequency': visit_frequency,
        'Customer_Lifetime_Score': customer_lifetime_score,
        'Engagement_Score': engagement_score,
    }
 
    for occ in OCCUPATIONS[1:]:
        row[f'Occupation_{occ}'] = 1 if occupation == occ else 0
    for c in CITIES[1:]:
        row[f'City_{c}'] = 1 if city == c else 0
    for cat in PRODUCT_CATEGORIES[1:]:
        row[f'Product_Category_{cat}'] = 1 if product_category == cat else 0
 
    row_df = pd.DataFrame([row])
    # Reindex to match training column order exactly; anything missing -> 0
    row_df = row_df.reindex(columns=feature_list, fill_value=0)
    return row_df
 
st.sidebar.title("MarketPulse")
page = st.sidebar.radio("Navigate", [
    "Home",
    "Dataset Explorer",
    "Preprocessing",
    "Exploratory Analysis",
    "Regression Module",
    "Classification Module",
    "Model Comparison"
])
 

if page == "Home":
    st.title("MarketPulse — Retail Sales & Customer Conversion Analytics")
    st.markdown("""
    An end-to-end machine learning platform combining **regression** and **classification**
    to answer two key business questions about retail customers:
 
    1. **How much revenue will this customer generate?** — solved with Linear Regression
    2. **Will this customer purchase the product?** — solved with Logistic Regression
    """)
 
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{df.shape[0]:,}")
    col2.metric("Features", df.shape[1])
    col3.metric("Avg Purchase Amount", f"₹{df['Purchase_Amount'].mean():,.0f}")
    col4.metric("Purchase Rate", f"{(df['Purchased'] == 'Yes').mean()*100:.1f}%")
 
    st.markdown("---")
    st.subheader("Project architecture")
    st.markdown("""
    - **Regression target:** Purchase Amount (continuous)
    - **Classification target:** Purchased (Yes / No)
    - **Models:** Linear Regression, Ridge, Lasso, ElasticNet | Logistic Regression (baseline + tuned)
    - **Dataset:** Synthetic retail customer data, 8,000+ records, 70/15/15 train-val-test split
    """)
 
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
 
    st.subheader("Preview")
    st.dataframe(df.head(20))
 
    st.subheader("Statistics")
    st.dataframe(df.describe())
 
    st.subheader("Missing values (processed dataset)")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        st.dataframe(missing)
    else:
        st.success("No missing values remain — handled during preprocessing.")
 
    st.subheader("Correlation matrix")
    numeric_df = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)

elif page == "Preprocessing":
    st.title("Data Preprocessing")
    st.markdown("Comparing the **raw** dataset against the **processed** dataset used for modeling.")
 
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw data")
        st.write(f"Shape: {raw_df.shape}")
        st.write("Missing values:")
        st.dataframe(raw_df.isnull().sum()[raw_df.isnull().sum() > 0])
        st.write(f"Duplicate rows: {raw_df.duplicated().sum()}")
 
    with col2:
        st.subheader("Processed data")
        st.write(f"Shape: {df.shape}")
        st.write("Missing values:")
        remaining = df.isnull().sum()
        st.dataframe(remaining[remaining > 0] if remaining.sum() > 0 else pd.Series({"None": 0}))
        st.write(f"Duplicate rows: {df.duplicated().sum()}")
 
    st.markdown("---")
    st.subheader("Skew before vs after log transform")
    skew_col1, skew_col2 = st.columns(2)
    skew_col1.metric("Income — raw skew", f"{raw_df['Income'].skew():.2f}")
    skew_col2.metric("Income_log — transformed skew", f"{df['Income_log'].skew():.2f}")
 
    st.subheader("Encoding methods used")
    st.markdown("""
    - **Label Encoding** — Gender, Marketing_Campaign_Response, Purchased (binary categories)
    - **One-Hot Encoding** — Occupation, City, Product_Category (no natural order)
    - **Scaling** — StandardScaler applied to Age, Income_log, Previous_Purchases,
      Website_Visits, Time_on_Website
    """)

elif page == "Exploratory Analysis":
    st.title("Exploratory Data Analysis")
 
    numeric_cols = ['Age', 'Income', 'Previous_Purchases', 'Website_Visits',
                     'Time_on_Website', 'Purchase_Amount']
    available_cols = [c for c in numeric_cols if c in raw_df.columns]
 
    selected_col = st.selectbox("Select a feature to explore", available_cols)
 
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(raw_df[selected_col].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution of {selected_col}")
        st.pyplot(fig)
 
    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(y=raw_df[selected_col].dropna(), ax=ax)
        ax.set_title(f"Boxplot of {selected_col}")
        st.pyplot(fig)
 
    st.markdown("---")
    st.subheader("Target distributions")
    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots()
        sns.histplot(df['Purchase_Amount'], kde=True, bins=40, ax=ax)
        ax.set_title("Purchase Amount (Regression Target)")
        st.pyplot(fig)
 
    with col4:
        fig, ax = plt.subplots()
        sns.countplot(x='Purchased', data=df, ax=ax)
        ax.set_title("Purchased (Classification Target)")
        st.pyplot(fig)
 
    st.markdown("---")
    st.subheader("Feature vs Purchase Amount")
    scatter_col = st.selectbox("Compare against Purchase_Amount", available_cols, index=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=raw_df[scatter_col], y=raw_df['Purchase_Amount'], alpha=0.3, ax=ax)
    st.pyplot(fig)

elif page == "Regression Module":
    st.title("Regression Module — Predict Purchase Amount")
    st.markdown("Enter customer details to predict expected spending.")
 
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Age", 18, 70, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        income = st.number_input("Annual Income (₹)", min_value=3000, max_value=500000, value=50000, step=1000)
    with col2:
        occupation = st.selectbox("Occupation", OCCUPATIONS)
        city = st.selectbox("City", CITIES)
        previous_purchases = st.slider("Previous Purchases", 0, 20, 3)
    with col3:
        website_visits = st.slider("Website Visits", 0, 30, 6)
        time_on_website = st.slider("Time on Website (minutes)", 0.0, 90.0, 18.0)
        marketing_response = st.selectbox("Responded to Marketing Campaign?", ["Yes", "No"])
 
    product_category = st.selectbox("Product Category of Interest", PRODUCT_CATEGORIES)
 
    if st.button("Predict Purchase Amount", type="primary"):
        row = build_feature_row(age, gender, income, occupation, city, previous_purchases,
                                 website_visits, time_on_website, marketing_response,
                                 product_category, reg_features)
 
        row_scaled = pd.DataFrame(
            reg_scaler.transform(row[reg_features]),
            columns=reg_features
        )
 
        pred_log = reg_model.predict(row_scaled)[0]
        pred_amount = np.expm1(pred_log)
 
        st.markdown("---")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Predicted Purchase Amount", f"₹{pred_amount:,.0f}")
        col_b.metric("Model", "Ridge Regression")
        col_c.metric("Validation R²", f"{reg_comparison.loc[reg_comparison['Model'].str.contains('Ridge'), 'R2'].values[0]:.3f}")
 
        st.subheader("Feature contribution (top drivers)")
        coef_df = pd.DataFrame({
            'Feature': reg_features,
            'Coefficient': reg_model.coef_
        })
        coef_df['Contribution'] = coef_df['Coefficient'] * row_scaled[reg_features].values[0]
        coef_df = coef_df.reindex(coef_df['Contribution'].abs().sort_values(ascending=False).index).head(8)
 
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#1D9E75' if v > 0 else '#D85A30' for v in coef_df['Contribution']]
        ax.barh(coef_df['Feature'], coef_df['Contribution'], color=colors)
        ax.set_xlabel("Contribution to prediction")
        ax.invert_yaxis()
        st.pyplot(fig)
 
elif page == "Classification Module":
    st.title("Classification Module — Will They Purchase?")
    st.markdown("Enter customer details to predict purchase likelihood.")
 
    col1, col2, col3 = st.columns(3)
    with col1:
        age_c = st.slider("Age", 18, 70, 35, key="age_c")
        gender_c = st.selectbox("Gender", ["Male", "Female"], key="gender_c")
        income_c = st.number_input("Annual Income (₹)", min_value=3000, max_value=500000, value=50000, step=1000, key="income_c")
    with col2:
        occupation_c = st.selectbox("Occupation", OCCUPATIONS, key="occ_c")
        city_c = st.selectbox("City", CITIES, key="city_c")
        previous_purchases_c = st.slider("Previous Purchases", 0, 20, 3, key="pp_c")
    with col3:
        website_visits_c = st.slider("Website Visits", 0, 30, 6, key="wv_c")
        time_on_website_c = st.slider("Time on Website (minutes)", 0.0, 90.0, 18.0, key="tow_c")
        marketing_response_c = st.selectbox("Responded to Marketing Campaign?", ["Yes", "No"], key="mr_c")
 
    product_category_c = st.selectbox("Product Category of Interest", PRODUCT_CATEGORIES, key="pc_c")
 
    if st.button("Predict Purchase Likelihood", type="primary"):
        row = build_feature_row(age_c, gender_c, income_c, occupation_c, city_c, previous_purchases_c,
                                 website_visits_c, time_on_website_c, marketing_response_c,
                                 product_category_c, clf_features)
 
        # Same fix as the regression module: scale ALL columns, in training order.
        row_scaled = pd.DataFrame(
            clf_scaler.transform(row[clf_features]),
            columns=clf_features
        )
 
        prob = clf_model.predict_proba(row_scaled)[0][1]
        prediction = "Yes" if prob >= 0.5 else "No"
 
        st.markdown("---")
        col_a, col_b = st.columns(2)
        col_a.metric("Prediction", prediction)
        col_b.metric("Purchase Probability", f"{prob*100:.1f}%")
 
        fig, ax = plt.subplots(figsize=(6, 1.2))
        ax.barh([0], [1], color='#E6F1FB')
        ax.barh([0], [prob], color='#1D9E75' if prob >= 0.5 else '#D85A30')
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("Purchase probability")
        st.pyplot(fig)
 
elif page == "Model Comparison":
    st.title("Model Comparison")
 
    st.subheader("Regression models — Linear, Ridge, Lasso, ElasticNet")
    st.dataframe(reg_comparison)
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(reg_comparison['Model'], reg_comparison['R2'], color='#378ADD')
    ax.set_ylabel("R² Score")
    ax.set_title("Regression Model Comparison — R²")
    plt.xticks(rotation=15)
    st.pyplot(fig)
 
    st.markdown("---")
    st.subheader("Classification models — Baseline vs Tuned")
    st.dataframe(clf_comparison)
 
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metrics_to_plot))
    width = 0.35
    for i, (_, row) in enumerate(clf_comparison.iterrows()):
        ax.bar(x + i * width, [row[m] for m in metrics_to_plot], width, label=row['Model'])
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metrics_to_plot)
    ax.set_title("Classification Model Comparison")
    ax.legend()
    st.pyplot(fig)
 