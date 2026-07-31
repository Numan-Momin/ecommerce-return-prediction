import streamlit as st
import sys

# Prevent running the script directly with `python app.py`.
# Streamlit apps must be started with `streamlit run app.py` so the
# ScriptRunContext is available. Exit with a clear message if not.
try:
    from streamlit.runtime.scriptrunner.script_run_context import get_script_run_ctx
    if get_script_run_ctx() is None:
        print("Please start the app with: streamlit run app.py\nDo NOT run: python app.py")
        sys.exit(0)
except Exception:
    # If import fails for some Streamlit versions, continue; the runtime
    # warnings will still appear if run incorrectly.
    pass
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import logging

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Import dataset generator from backend to regenerate if CSV missing/corrupt
try:
    from backend import generate_dataset
except Exception:
    generate_dataset = None
    logging.debug("Could not import generate_dataset from backend; dataset regeneration disabled.")

@st.cache_resource
def load_model():
    """Load dataset and train the return prediction model."""
    csv_path = Path("advanced_ecommerce.csv")
    try:
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            raise pd.errors.EmptyDataError
        df = pd.read_csv(csv_path)
        if df.empty or "return_status" not in df.columns:
            raise pd.errors.EmptyDataError
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        if generate_dataset is not None:
            generate_dataset(str(csv_path))
        else:
            # create a minimal safe dataframe if regeneration is unavailable
            cols = [
                "user_id",
                "product_id",
                "category",
                "price",
                "rating",
                "delivery_days",
                "discount",
                "customer_age",
                "order_frequency",
                "product_quality",
                "city",
                "payment_method",
                "return_status",
            ]
            df = pd.DataFrame(columns=cols)

    # Define all possible categories, cities, and payment methods to fit encoders on
    all_categories = ["Electronics", "Clothing", "Home", "Books", "Sports", "Beauty & Personal Care", "Toys & Games"]
    all_cities = ["Mumbai", "Delhi", "Bangalore", "Pune", "Hyderabad"]
    all_payment_methods = ["UPI", "COD", "Card"]

    le_cat = LabelEncoder()
    le_city = LabelEncoder()
    le_pay = LabelEncoder()

    # Fit encoders on all possible values (including UI options)
    le_cat.fit(all_categories)
    le_city.fit(all_cities)
    le_pay.fit(all_payment_methods)

    # Build safe mapping functions to avoid transform errors on unseen values
    cat_map = {label: int(code) for code, label in enumerate(le_cat.classes_)}
    city_map = {label: int(code) for code, label in enumerate(le_city.classes_)}
    pay_map = {label: int(code) for code, label in enumerate(le_pay.classes_)}

    # Transform the dataframe using the mappings; unknowns -> 0
    if "category" in df.columns:
        df["category"] = df["category"].apply(lambda x: cat_map.get(x, 0))
    else:
        df["category"] = 0

    if "city" in df.columns:
        df["city"] = df["city"].apply(lambda x: city_map.get(x, 0))
    else:
        df["city"] = 0

    if "payment_method" in df.columns:
        df["payment_method"] = df["payment_method"].apply(lambda x: pay_map.get(x, 0))
    else:
        df["payment_method"] = 0

    df["price_per_day"] = df["price"].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0) / df["delivery_days"].replace(0, np.nan).fillna(1)
    df["value_score"] = df.apply(lambda r: float(r["rating"]) / max(float(r.get("price", 1)), 1e-6), axis=1)
    df["delivery_risk"] = df.apply(lambda r: float(r.get("delivery_days", 1)) / max(float(r.get("rating", 1)), 1e-6), axis=1)

    X = df[
        [
            "price",
            "category",
            "rating",
            "delivery_days",
            "discount",
            "customer_age",
            "order_frequency",
            "product_quality",
            "city",
            "payment_method",
            "price_per_day",
            "value_score",
            "delivery_risk",
        ]
    ]

    y = df["return_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        tree_method="hist",
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    try:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=10,
            verbose=False,
        )
    except TypeError:
        model.fit(X_train, y_train)

    return model, le_cat, le_city, le_pay

# Custom CSS for professional styling
def apply_custom_css():
    st.markdown("""
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #ffffff !important;
        }
        
        .main {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #ffffff;
        }
        
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2rem 2rem;
            border-radius: 15px;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
            text-align: center;
        }
        
        .main-header h1 {
            font-size: 2.5em;
            margin-bottom: 0.5rem;
            font-weight: 700;
            color: white;
        }
        
        .main-header p {
            font-size: 1.1em;
            opacity: 0.95;
            font-weight: 300;
            color: white;
        }
        
        .input-card {
            background: rgba(255, 255, 255, 0.05);
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .card-title {
            font-size: 1.4em;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 1.5rem;
            border-left: 4px solid #667eea;
            padding-left: 1rem;
        }
        
        .result-card {
            background: rgba(255, 255, 255, 0.05);
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
            margin-top: 2rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .result-title {
            font-size: 1.8em;
            font-weight: 700;
            margin-bottom: 1.5rem;
            text-align: center;
            color: #ffffff;
        }
        
        .risk-high {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-size: 1.2em;
            font-weight: 600;
            margin: 1rem 0;
        }
        
        .risk-medium {
            background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-size: 1.2em;
            font-weight: 600;
            margin: 1rem 0;
        }
        
        .risk-low {
            background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-size: 1.2em;
            font-weight: 600;
            margin: 1rem 0;
        }
        
        .metric-box {
            background: rgba(102, 126, 234, 0.15);
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            border-left: 4px solid #667eea;
            margin: 0.5rem 0;
            border: 1px solid rgba(102, 126, 234, 0.3);
        }
        
        .metric-value {
            font-size: 2.2em;
            font-weight: 700;
            color: #667eea;
            margin: 0.5rem 0;
        }
        
        .metric-label {
            font-size: 1em;
            color: #ffffff;
            font-weight: 500;
        }
        
        .btn-predict {
            width: 100%;
            padding: 1rem;
            font-size: 1.1em;
            font-weight: 600;
            border: none;
            border-radius: 8px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            cursor: pointer;
            transition: all 0.3s ease;
            margin-top: 1rem;
        }
        
        /* Streamlit custom components */
        label {
            color: #ffffff !important;
        }
        
        .stMarkdown {
            color: #ffffff !important;
        }
        
        h2, h3 {
            color: #ffffff !important;
        }
    </style>
    """, unsafe_allow_html=True)

# Load model and apply styling
model, le_cat, le_city, le_pay = load_model()
apply_custom_css()

# Page configuration
st.set_page_config(
    page_title="E-Commerce Return Prediction",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Header
st.markdown("""
    <div class="main-header">
        <h1>🛒 Intelligent E-Commerce Return Prediction</h1>
        <p>Advanced ML-powered system to predict product returns & optimize inventory</p>
    </div>
""", unsafe_allow_html=True)

# Input section
st.markdown('<div class="input-card">', unsafe_allow_html=True)
st.markdown('<div class="card-title">📝 Product Details</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.markdown("**Product Information**")
    category = st.selectbox(
        "Category", 
        ["Electronics", "Clothing", "Home", "Books", "Sports", "Beauty & Personal Care", "Toys & Games"],
        label_visibility="collapsed"
    )
    price = st.number_input("Price (₹)", 100, 5000, 1000, label_visibility="collapsed")
    rating = st.slider("Product Rating", 1.0, 5.0, 3.0, step=0.1)

with col2:
    st.markdown("**Delivery & Discount**")
    delivery = st.slider("Delivery Days", 1, 10, 3)
    discount = st.slider("Discount (%)", 0, 40, 10)
    quality = st.slider("Product Quality", 1.0, 5.0, 3.0, step=0.1)

with col3:
    st.markdown("**Customer Info**")
    age = st.slider("Customer Age", 18, 60, 25)
    freq = st.slider("Order Frequency", 1, 20, 5)
    city = st.selectbox("City", ["Mumbai", "Delhi", "Bangalore", "Pune", "Hyderabad"], label_visibility="collapsed", key="city")

payment = st.selectbox("Payment Method", ["UPI", "COD", "Card"], label_visibility="collapsed", key="payment")

st.markdown('</div>', unsafe_allow_html=True)

# Prediction button
col_btn = st.columns([1, 1, 1])
with col_btn[1]:
    predict_button = st.button(
        "🔍 Analyze & Predict",
        use_container_width=True,
        type="primary"
    )

# Results section
if predict_button:
    price_per_day = price / delivery
    value_score = rating / price
    delivery_risk = delivery / rating

    cat_val = le_cat.transform([category])[0]
    city_val = le_city.transform([city])[0]
    pay_val = le_pay.transform([payment])[0]

    prob = model.predict_proba(
        [
            [
                price,
                cat_val,
                rating,
                delivery,
                discount,
                age,
                freq,
                quality,
                city_val,
                pay_val,
                price_per_day,
                value_score,
                delivery_risk,
            ]
        ]
    )[0][1]

    # Discount Logic
    if prob > 0.6:
        disc = 25
        risk_level = "HIGH"
        risk_color = "risk-high"
        stock_action = "⚠️ Reduce Stock"
    elif prob > 0.4:
        disc = 15
        risk_level = "MEDIUM"
        risk_color = "risk-medium"
        stock_action = "⚖️ Maintain Stock"
    elif prob > 0.25:
        disc = 10
        risk_level = "LOW"
        risk_color = "risk-low"
        stock_action = "✅ Increase Stock (Cautious)"
    else:
        disc = 5
        risk_level = "VERY LOW"
        risk_color = "risk-low"
        stock_action = "✅ Increase Stock"

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown('<div class="result-title">📊 Analysis Results</div>', unsafe_allow_html=True)
    
    # Main metrics row
    res_col1, res_col2, res_col3 = st.columns(3)
    
    with res_col1:
        st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Return Probability</div>
                <div class="metric-value">{round(prob * 100, 2)}%</div>
            </div>
        """, unsafe_allow_html=True)
    
    with res_col2:
        st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Suggested Discount</div>
                <div class="metric-value">{disc}%</div>
            </div>
        """, unsafe_allow_html=True)
    
    with res_col3:
        st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Risk Level</div>
                <div class="metric-value">{risk_level}</div>
            </div>
        """, unsafe_allow_html=True)
    
    # Visual gauge
    st.markdown("---")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        title={'text': "Return Risk Gauge", 'font': {'size': 24, 'color': '#333'}},
        delta={'reference': 50, 'increasing': {'color': '#f5576c'}, 'decreasing': {'color': '#30cfd0'}},
        number={'font': {'size': 48, 'color': '#667eea'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#333', 'tickfont': {'size': 12, 'color': '#333'}},
            'bar': {'color': "#667eea", 'thickness': 0.1},
            'steps': [
                {'range': [0, 25], 'color': "#d4edda"},
                {'range': [25, 50], 'color': "#fff3cd"},
                {'range': [50, 75], 'color': "#f8d7da"},
                {'range': [75, 100], 'color': "#f5c6cb"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 60
            }
        }
    ))
    
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial", size=16, color='#333')
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Stock Decision
    st.markdown(f'<div class="{risk_color}">{stock_action}</div>', unsafe_allow_html=True)
    
    # Additional insights
    st.markdown("### 💡 Insights & Recommendations")
    
    insight_col1, insight_col2 = st.columns(2)
    
    with insight_col1:
        st.info(f"""
        **Product Analysis:**
        - Rating: {rating}/5.0
        - Price: ₹{price}
        - Delivery: {delivery} days
        - Quality: {quality}/5.0
        """)
    
    with insight_col2:
        st.warning(f"""
        **Business Recommendation:**
        - Suggested Discount: {disc}%
        - Expected Impact: Reduce returns by ~{min(20, disc * 0.5):.0f}%
        - Inventory Action: {stock_action.split('→')[1].strip() if '→' in stock_action else stock_action.split(' ', 1)[1] if ' ' in stock_action else stock_action}
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)
