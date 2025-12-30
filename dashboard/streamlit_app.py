"""
Streamlit dashboard for Customer Churn Prediction System.
"""
import os
import json
import time
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Configure page
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_V1_STR = "/api/v1"

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


class APIClient:
    """Client for interacting with the prediction API."""
    
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.session = requests.Session()
    
    def _make_request(self, method: str, endpoint: str, **kwargs) -> dict:
        """Make HTTP request with error handling."""
        url = f"{self.base_url}{endpoint}"
        
        try:
            response = self.session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            st.error(f"API Error: {str(e)}")
            return None
    
    def health_check(self) -> dict:
        """Check API health."""
        return self._make_request("GET", f"{API_V1_STR}/predictions/health")
    
    def get_model_info(self) -> dict:
        """Get model information."""
        return self._make_request("GET", f"{API_V1_STR}/predictions/model-info")
    
    def predict_single(self, customer_data: dict, include_explanation: bool = True) -> dict:
        """Make single prediction."""
        payload = {
            "customer_data": customer_data,
            "include_explanation": include_explanation
        }
        return self._make_request("POST", f"{API_V1_STR}/predictions/predict", json=payload)
    
    def predict_batch(self, customers_data: list, include_explanations: bool = False) -> dict:
        """Make batch prediction."""
        payload = {
            "customers": customers_data,
            "include_explanations": include_explanations
        }
        return self._make_request("POST", f"{API_V1_STR}/predictions/predict-batch", json=payload)
    
    def get_stats(self) -> dict:
        """Get prediction statistics."""
        return self._make_request("GET", f"{API_V1_STR}/predictions/stats")
    
    def simulate_predictions(self, num_samples: int = 100) -> dict:
        """Simulate predictions."""
        return self._make_request("POST", f"{API_V1_STR}/predictions/simulate", 
                                params={"num_samples": num_samples})


# Initialize API client
api_client = APIClient(API_BASE_URL)


def render_header():
    """Render dashboard header."""
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")


def render_sidebar():
    """Render sidebar with navigation and controls."""
    st.sidebar.title("Navigation")
    
    # Page selection
    page = st.sidebar.selectbox(
        "Select Page",
        ["Overview", "Single Prediction", "Batch Prediction", "Model Info", "Analytics"]
    )
    
    st.sidebar.markdown("---")
    
    # API Status
    st.sidebar.subheader("API Status")
    health = api_client.health_check()
    
    if health:
        status_color = "🟢" if health.get("status") == "healthy" else "🔴"
        st.sidebar.write(f"{status_color} {health.get('status', 'Unknown')}")
        
        if health.get("model_loaded"):
            st.sidebar.write("✅ Model Loaded")
        else:
            st.sidebar.write("❌ Model Not Loaded")
    else:
        st.sidebar.write("🔴 API Unreachable")
    
    st.sidebar.markdown("---")
    
    # Settings
    st.sidebar.subheader("Settings")
    st.sidebar.text_input("API Base URL", value=API_BASE_URL, key="api_url")
    
    return page


def render_overview():
    """Render overview page with system metrics and stats."""
    st.header("📈 System Overview")
    
    # Get statistics
    stats = api_client.get_stats()
    model_info = api_client.get_model_info()
    
    if not stats:
        st.error("Unable to fetch statistics from API")
        return
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Predictions", 
            stats.get("total_predictions", 0),
            delta=None
        )
    
    with col2:
        churn_rate = stats.get("churn_rate", 0) * 100
        st.metric(
            "Churn Rate", 
            f"{churn_rate:.2f}%",
            delta=None
        )
    
    with col3:
        st.metric(
            "Avg Probability", 
            f"{stats.get('avg_probability', 0):.3f}",
            delta=None
        )
    
    with col4:
        st.metric(
            "Recent (24h)", 
            stats.get("recent_predictions_24h", 0),
            delta=None
        )
    
    st.markdown("---")
    
    # Model Information
    if model_info:
        st.subheader("🤖 Model Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Model Name:**")
            st.write(model_info.get("model_name", "Unknown"))
        
        with col2:
            st.write("**Model Version:**")
            st.write(model_info.get("model_version", "Unknown"))
        
        with col3:
            st.write("**Model Type:**")
            st.write(model_info.get("model_type", "Unknown"))
        
        st.write("**Feature Count:**")
        st.write(model_info.get("feature_count", 0))
    
    st.markdown("---")
    
    # Recent Activity Chart
    if stats.get("recent_predictions_24h", 0) > 0:
        st.subheader("📊 Recent Activity")
        
        # Create sample data for demonstration
        hours = list(range(24))
        activity = [np.random.poisson(5) for _ in range(24)]  # Sample data
        
        fig = go.Figure(data=go.Bar(
            x=hours,
            y=activity,
            name="Predictions per Hour"
        ))
        
        fig.update_layout(
            title="Prediction Activity (Last 24 Hours)",
            xaxis_title="Hour of Day",
            yaxis_title="Number of Predictions"
        )
        
        st.plotly_chart(fig, use_container_width=True)


def render_single_prediction():
    """Render single prediction interface."""
    st.header("🔮 Single Customer Prediction")
    
    # Input form
    with st.form("single_prediction_form"):
        st.subheader("Customer Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Numerical features
            st.write("**Basic Information**")
            age = st.number_input("Age", min_value=18, max_value=120, value=45)
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=24)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=89.99)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=2159.76)
            
            st.write("**Service Usage**")
            num_services = st.number_input("Number of Services", min_value=0, max_value=8, value=3)
            support_tickets = st.number_input("Support Tickets", min_value=0, max_value=50, value=1)
            days_since_login = st.number_input("Days Since Last Login", min_value=0, max_value=365, value=7)
        
        with col2:
            # Categorical features
            st.write("**Customer Profile**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["Yes", "No"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            
            st.write("**Services**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            
        # Additional categorical features in expandable sections
        with st.expander("Additional Services"):
            col1, col2 = st.columns(2)
            
            with col1:
                device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            
            with col2:
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", 
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
        
        # Include explanation checkbox
        include_explanation = st.checkbox("Include SHAP Explanation", value=True)
        
        # Submit button
        submitted = st.form_submit_button("🔮 Predict Churn", type="primary")
        
        if submitted:
            # Prepare input data
            customer_data = {
                "age": age,
                "tenure": tenure,
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "num_services": num_services,
                "support_tickets": support_tickets,
                "days_since_last_login": days_since_login,  # Fixed field name
                "gender": gender,
                "senior_citizen": senior_citizen,
                "partner": partner,
                "dependents": dependents,
                "phone_service": phone_service,
                "multiple_lines": multiple_lines,
                "internet_service": internet_service,
                "online_security": online_security,
                "online_backup": online_backup,
                "device_protection": device_protection,
                "tech_support": tech_support,
                "streaming_tv": streaming_tv,
                "streaming_movies": streaming_movies,
                "contract": contract,
                "paperless_billing": paperless_billing,
                "payment_method": payment_method
            }
            
            # Make prediction
            with st.spinner("Making prediction..."):
                result = api_client.predict_single(customer_data, include_explanation)
            
            if result:
                # Display results
                st.markdown("---")
                st.subheader("🎯 Prediction Results")
                
                # Prediction outcome
                prediction = result.get("prediction", 0)
                probability = result.get("probability", 0.0)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if prediction == 1:
                        st.markdown('<div class="error-box">⚠️ Customer Likely to Churn</div>', 
                                   unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="success-box">✅ Customer Likely to Stay</div>', 
                                   unsafe_allow_html=True)
                
                with col2:
                    st.metric("Churn Probability", f"{probability:.3f}")
                
                with col3:
                    st.metric("Processing Time", f"{result.get('processing_time_ms', 0):.2f} ms")
                
                # Probability gauge
                st.subheader("📊 Probability Distribution")
                
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = probability * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability (%)"},
                    delta = {'reference': 50},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "lightcoral"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Explanation
                if include_explanation and result.get("explanation"):
                    st.subheader("🔍 Feature Explanation")
                    
                    explanation = result["explanation"]
                    top_features = explanation.get("top_features", {})
                    
                    if top_features:
                        # Create feature importance chart
                        features = list(top_features.keys())[:10]
                        importance = list(top_features.values())[:10]
                        
                        fig = go.Figure(data=[
                            go.Bar(
                                x=importance,
                                y=features,
                                orientation='h',
                                marker_color=['red' if x < 0 else 'green' for x in importance]
                            )
                        ])
                        
                        fig.update_layout(
                            title="Top 10 Feature Contributions",
                            xaxis_title="Contribution to Prediction",
                            yaxis_title="Features"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Feature explanations
                        st.write("**Feature Impact:**")
                        for feature, contribution in list(top_features.items())[:5]:
                            direction = "increases" if contribution > 0 else "decreases"
                            st.write(f"• **{feature}**: {direction} churn probability ({contribution:.3f})")


def render_batch_prediction():
    """Render batch prediction interface."""
    st.header("📋 Batch Customer Prediction")
    
    # File upload
    st.subheader("Upload Customer Data")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file with customer data. The file should contain all required features."
    )
    
    if uploaded_file is not None:
        try:
            # Read and display data
            df = pd.read_csv(uploaded_file)
            
            st.write(f"📄 **File:** {uploaded_file.name}")
            st.write(f"📊 **Records:** {len(df)}")
            
            # Display sample data
            st.subheader("👀 Data Preview")
            st.dataframe(df.head())
            
            # Validate data
            st.subheader("✅ Data Validation")
            
            # Required features (should match the API schema)
            required_features = [
                'age', 'tenure', 'monthly_charges', 'total_charges',
                'num_services', 'support_tickets', 'days_since_last_login',
                'gender', 'senior_citizen', 'partner', 'dependents',
                'phone_service', 'multiple_lines', 'internet_service',
                'online_security', 'online_backup', 'device_protection',
                'tech_support', 'streaming_tv', 'streaming_movies',
                'contract', 'paperless_billing', 'payment_method'
            ]
            
            missing_features = [f for f in required_features if f not in df.columns]
            
            if missing_features:
                st.error(f"❌ Missing required features: {', '.join(missing_features)}")
            else:
                st.success("✅ All required features present")
                
                # Data statistics
                st.subheader("📈 Data Statistics")
                st.dataframe(df.describe())
                
                # Batch prediction
                st.subheader("🔮 Batch Prediction")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    include_explanations = st.checkbox("Include Explanations", value=False)
                
                with col2:
                    max_records = st.number_input(
                        "Max Records to Process",
                        min_value=1,
                        max_value=len(df),
                        value=min(100, len(df))
                    )
                
                if st.button("🚀 Start Batch Prediction", type="primary"):
                    # Limit records
                    df_subset = df.head(max_records)
                    
                    # Convert to list of dictionaries
                    customers_data = df_subset.to_dict('records')
                    
                    # Make batch prediction
                    with st.spinner(f"Processing {len(customers_data)} records..."):
                        result = api_client.predict_batch(customers_data, include_explanations)
                    
                    if result:
                        # Display results
                        st.markdown("---")
                        st.subheader("📊 Batch Results")
                        
                        # Summary metrics
                        summary = result.get("summary", {})
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Records", result.get("total_records", 0))
                        
                        with col2:
                            st.metric("Valid Records", result.get("valid_records", 0))
                        
                        with col3:
                            st.metric("Churn Predictions", summary.get("churn_count", 0))
                        
                        with col4:
                            churn_rate = summary.get("churn_rate", 0) * 100
                            st.metric("Churn Rate", f"{churn_rate:.2f}%")
                        
                        # Processing time
                        st.metric("Processing Time", f"{result.get('processing_time_ms', 0):.2f} ms")
                        
                        # Results table
                        st.subheader("📋 Prediction Results")
                        
                        # Create results dataframe
                        results_data = []
                        for item in result.get("results", []):
                            results_data.append({
                                "Record": item.get("record_index", 0),
                                "Prediction": "Churn" if item.get("prediction", 0) == 1 else "Stay",
                                "Probability": f"{item.get('probability', 0):.3f}"
                            })
                        
                        results_df = pd.DataFrame(results_data)
                        st.dataframe(results_df)
                        
                        # Download results
                        st.subheader("💾 Download Results")
                        
                        # Convert to CSV
                        csv_data = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results (CSV)",
                            data=csv_data,
                            file_name=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                        
                        # Probability distribution
                        st.subheader("📊 Probability Distribution")
                        
                        probabilities = [item.get("probability", 0) for item in result.get("results", [])]
                        
                        fig = go.Figure(data=[go.Histogram(x=probabilities, nbinsx=20)])
                        fig.update_layout(
                            title="Distribution of Churn Probabilities",
                            xaxis_title="Churn Probability",
                            yaxis_title="Count"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    
    else:
        st.info("📤 Please upload a CSV file to get started.")
        
        # Sample format
        st.subheader("📝 Sample CSV Format")
        
        sample_data = {
            'age': [45, 32, 67],
            'tenure': [24, 12, 48],
            'monthly_charges': [89.99, 65.50, 125.75],
            'total_charges': [2159.76, 786.00, 6036.00],
            'num_services': [3, 2, 5],
            'support_tickets': [1, 0, 3],
            'days_since_last_login': [7, 1, 30],
            'gender': ['Female', 'Male', 'Female'],
            'senior_citizen': ['No', 'No', 'Yes'],
            'partner': ['Yes', 'No', 'Yes'],
            'dependents': ['No', 'No', 'Yes'],
            'phone_service': ['Yes', 'Yes', 'Yes'],
            'multiple_lines': ['Yes', 'No', 'Yes'],
            'internet_service': ['Fiber optic', 'DSL', 'Fiber optic'],
            'online_security': ['No', 'Yes', 'No'],
            'online_backup': ['Yes', 'No', 'Yes'],
            'device_protection': ['No', 'No', 'Yes'],
            'tech_support': ['No', 'Yes', 'No'],
            'streaming_tv': ['Yes', 'No', 'Yes'],
            'streaming_movies': ['No', 'No', 'Yes'],
            'contract': ['Month-to-month', 'One year', 'Two year'],
            'paperless_billing': ['Yes', 'No', 'Yes'],
            'payment_method': ['Electronic check', 'Credit card (automatic)', 'Bank transfer (automatic)']
        }
        
        sample_df = pd.DataFrame(sample_data)
        st.dataframe(sample_df)
        
        # Download sample
        csv_data = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Sample CSV",
            data=csv_data,
            file_name="sample_customer_data.csv",
            mime="text/csv"
        )


def render_model_info():
    """Render model information page."""
    st.header("🤖 Model Information")
    
    # Get model info
    model_info = api_client.get_model_info()
    
    if not model_info:
        st.error("Unable to fetch model information")
        return
    
    # Basic model info
    st.subheader("📋 Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Name:**")
        st.write(model_info.get("model_name", "Unknown"))
        
        st.write("**Model Version:**")
        st.write(model_info.get("model_version", "Unknown"))
        
        st.write("**Model Type:**")
        st.write(model_info.get("model_type", "Unknown"))
    
    with col2:
        st.write("**Feature Count:**")
        st.write(model_info.get("feature_count", 0))
        
        st.write("**Model Status:**")
        if model_info.get("is_loaded"):
            st.success("✅ Loaded and Ready")
        else:
            st.error("❌ Not Loaded")
        
        st.write("**Training Date:**")
        st.write(model_info.get("trained_at", "Unknown"))
    
    # Feature information
    st.subheader("🔍 Features")
    
    feature_names = model_info.get("feature_names", [])
    
    if feature_names:
        st.write(f"**Total Features:** {len(feature_names)}")
        
        # Display features in columns
        cols = st.columns(3)
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                st.write(f"• {feature}")
    else:
        st.warning("No feature information available")
    
    # Model performance (would be fetched from training logs)
    st.subheader("📈 Model Performance")
    
    # Sample performance metrics (would come from actual model evaluation)
    performance_data = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "Value": [0.85, 0.82, 0.78, 0.80, 0.87]
    }
    
    performance_df = pd.DataFrame(performance_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.dataframe(performance_df, hide_index=True)
    
    with col2:
        # Performance gauge chart
        fig = go.Figure()
        
        for i, (metric, value) in enumerate(zip(performance_data["Metric"], performance_data["Value"])):
            fig.add_trace(go.Indicator(
                mode = "gauge+number",
                value = value * 100,
                domain = {'x': [(i % 2) * 0.5, (i % 2) * 0.5 + 0.45], 
                         'y': [(i // 2) * 0.5, (i // 2) * 0.5 + 0.45]},
                title = {'text': metric},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "lightblue"},
                        {'range': [80, 100], 'color': "darkblue"}
                    ]
                }
            ))
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def render_analytics():
    """Render analytics page with charts and insights."""
    st.header("📊 Analytics & Insights")
    
    # Get statistics
    stats = api_client.get_stats()
    
    if not stats:
        st.error("Unable to fetch statistics")
        return
    
    # Prediction trends
    st.subheader("📈 Prediction Trends")
    
    # Sample trend data (would come from actual database)
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    predictions = np.random.poisson(20, 30)  # Sample data
    churn_predictions = np.random.poisson(8, 30)  # Sample data
    
    trend_df = pd.DataFrame({
        'Date': dates,
        'Total Predictions': predictions,
        'Churn Predictions': churn_predictions,
        'Churn Rate': churn_predictions / predictions * 100
    })
    
    # Line chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=trend_df['Date'],
        y=trend_df['Total Predictions'],
        mode='lines+markers',
        name='Total Predictions',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=trend_df['Date'],
        y=trend_df['Churn Predictions'],
        mode='lines+markers',
        name='Churn Predictions',
        line=dict(color='red')
    ))
    
    fig.update_layout(
        title="Prediction Trends (Last 30 Days)",
        xaxis_title="Date",
        yaxis_title="Number of Predictions"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Churn rate over time
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=trend_df['Date'],
        y=trend_df['Churn Rate'],
        mode='lines+markers',
        name='Churn Rate (%)',
        line=dict(color='orange')
    ))
    
    fig.update_layout(
        title="Churn Rate Trend (Last 30 Days)",
        xaxis_title="Date",
        yaxis_title="Churn Rate (%)"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Probability distribution
    st.subheader("📊 Probability Distribution Analysis")
    
    # Sample probability data
    probabilities = np.random.beta(2, 5, 1000)  # Sample data
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Probability Histogram", "Box Plot", "Q-Q Plot", "Cumulative Distribution"),
        specs=[[{"type": "histogram"}, {"type": "box"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Histogram
    fig.add_trace(
        go.Histogram(x=probabilities, nbinsx=20, name="Histogram"),
        row=1, col=1
    )
    
    # Box plot
    fig.add_trace(
        go.Box(y=probabilities, name="Box Plot"),
        row=1, col=2
    )
    
    # Q-Q plot (simplified)
    sorted_probs = np.sort(probabilities)
    theoretical_quantiles = np.linspace(0, 1, len(sorted_probs))
    
    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=sorted_probs,
            mode='markers',
            name="Q-Q Plot"
        ),
        row=2, col=1
    )
    
    # Cumulative distribution
    cumulative = np.arange(1, len(probabilities) + 1) / len(probabilities)
    sorted_probs = np.sort(probabilities)
    
    fig.add_trace(
        go.Scatter(
            x=sorted_probs,
            y=cumulative,
            mode='lines',
            name="CDF"
        ),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature analysis
    st.subheader("🔍 Feature Analysis")
    
    # Sample feature importance data
    feature_importance = {
        "contract_Month-to-month": 0.23,
        "internet_service_Fiber optic": 0.18,
        "tenure": -0.15,
        "monthly_charges": 0.12,
        "payment_method_Electronic check": 0.10,
        "online_security_No": 0.08,
        "tech_support_No": 0.07,
        "senior_citizen_Yes": 0.05,
        "streaming_movies_No": -0.04,
        "device_protection_No": 0.03
    }
    
    # Feature importance chart
    features = list(feature_importance.keys())
    importance = list(feature_importance.values())
    
    fig = go.Figure(data=[
        go.Bar(
            x=importance,
            y=features,
            orientation='h',
            marker_color=['red' if x < 0 else 'green' for x in importance]
        )
    ])
    
    fig.update_layout(
        title="Top 10 Feature Importance",
        xaxis_title="Importance Score",
        yaxis_title="Features"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Business insights
    st.subheader("💡 Business Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Key Findings:**
        - Month-to-month contracts show highest churn risk
        - Fiber optic customers have higher churn probability
        - Longer tenure reduces churn risk
        - Electronic check payments correlate with churn
        - Lack of online security increases churn risk
        """)
    
    with col2:
        st.markdown("""
        **Recommendations:**
        - Offer incentives for longer contracts
        - Investigate fiber optic service quality issues
        - Implement loyalty programs for long-term customers
        - Promote automatic payment methods
        - Bundle security services with internet plans
        """)
    
    # Simulation tool
    st.subheader("🎯 What-If Simulator")
    
    with st.form("simulation_form"):
        st.write("Simulate different customer scenarios:")
        
        num_samples = st.number_input(
            "Number of Samples",
            min_value=10,
            max_value=1000,
            value=100,
            step=10
        )
        
        if st.form_submit_button("🎲 Run Simulation"):
            with st.spinner("Running simulation..."):
                result = api_client.simulate_predictions(num_samples)
            
            if result:
                summary = result.get("summary", {})
                
                st.success(f"✅ Simulation completed for {num_samples} samples")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Churn Count", summary.get("churn_count", 0))
                
                with col2:
                    churn_rate = summary.get("churn_rate", 0) * 100
                    st.metric("Churn Rate", f"{churn_rate:.2f}%")
                
                with col3:
                    avg_prob = summary.get("avg_probability", 0)
                    st.metric("Avg Probability", f"{avg_prob:.3f}")
                
                # Probability distribution from simulation
                if "probability_distribution" in summary:
                    dist_data = summary["probability_distribution"]
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(dist_data.keys()),
                            y=list(dist_data.values()),
                            name="Probability Distribution"
                        )
                    ])
                    
                    fig.update_layout(
                        title="Simulation Probability Distribution",
                        xaxis_title="Probability Range",
                        yaxis_title="Count"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application entry point."""
    # Render header
    render_header()
    
    # Render sidebar and get selected page
    page = render_sidebar()
    
    # Render selected page
    if page == "Overview":
        render_overview()
    elif page == "Single Prediction":
        render_single_prediction()
    elif page == "Batch Prediction":
        render_batch_prediction()
    elif page == "Model Info":
        render_model_info()
    elif page == "Analytics":
        render_analytics()
    
    # Footer
    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color: gray;'>"
        f"Customer Churn Prediction Dashboard v1.0.0 | "
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        f"</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
