# app.py - House Price Prediction Web App

"""
Full-Stack ML Web Application
- User inputs house features
- ML model predicts price
- Saves predictions to database
- Shows history and visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from database import PredictionDatabase
import os

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ============================================================================
# LOAD ML MODEL
# ============================================================================

@st.cache_resource
def load_model():
    """Load the trained ML model and feature names"""
    try:
        with open('models/price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        with open('models/model_info.pkl', 'rb') as f:
            model_info = pickle.load(f)
        
        return model, feature_names, model_info
    except FileNotFoundError:
        st.error("⚠️ Model not found! Please run `python train_model.py` first.")
        st.stop()

# Load model
model, feature_names, model_info = load_model()

# Initialize database
db = PredictionDatabase()

# ============================================================================
# APP HEADER
# ============================================================================

st.title("🏠 House Price Predictor")
st.write("Enter house details to get an AI-powered price prediction!")

# Display model info
with st.expander("ℹ️ About this Model"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", model_info['model_type'])
    with col2:
        st.metric("Accuracy (R²)", f"{model_info['r2']*100:.2f}%")
    with col3:
        st.metric("Training Samples", f"{model_info['training_samples']:,}")

st.divider()

# ============================================================================
# TABS
# ============================================================================

tab1, tab2, tab3 = st.tabs(["🔮 Make Prediction", "📊 Prediction History", "📈 Analytics"])

# ============================================================================
# TAB 1: MAKE PREDICTION
# ============================================================================

with tab1:
    st.header("Enter House Details")
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Basic Features")
        
        bedrooms = st.slider(
            "Number of Bedrooms",
            min_value=1,
            max_value=6,
            value=3,
            help="Total number of bedrooms"
        )
        
        bathrooms = st.slider(
            "Number of Bathrooms",
            min_value=1,
            max_value=4,
            value=2,
            help="Total number of bathrooms"
        )
        
        sqft = st.number_input(
            "Square Footage",
            min_value=500,
            max_value=5000,
            value=1500,
            step=100,
            help="Total livable square footage"
        )
        
        age = st.slider(
            "Age of House (years)",
            min_value=0,
            max_value=50,
            value=10,
            help="How old is the house?"
        )
    
    with col2:
        st.subheader("Additional Details")
        
        location = st.selectbox(
            "Location Type",
            options=['Urban', 'Suburban', 'Rural'],
            help="Type of location"
        )
        
        condition = st.selectbox(
            "House Condition",
            options=['Excellent', 'Good', 'Fair', 'Poor'],
            help="Overall condition of the house"
        )
        
        # Show input summary
        st.info(f"""
        **Quick Summary:**
        - {bedrooms} bed, {bathrooms} bath
        - {sqft:,} sqft
        - {age} years old
        - {location}, {condition} condition
        """)
    
    # Predict button
    st.divider()
    
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        
        # Prepare input data
        input_data = {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'sqft': sqft,
            'age': age
        }
        
        # Add encoded categorical variables
        # Urban
        input_data['location_Urban'] = 1 if location == 'Urban' else 0
        input_data['location_Suburban'] = 1 if location == 'Suburban' else 0
        
        # Condition
        input_data['condition_Good'] = 1 if condition == 'Good' else 0
        input_data['condition_Fair'] = 1 if condition == 'Fair' else 0
        input_data['condition_Poor'] = 1 if condition == 'Poor' else 0
        
        # Create DataFrame with correct feature order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[feature_names]  # Ensure correct order
        
        # Make prediction
        with st.spinner("Predicting price..."):
            prediction = model.predict(input_df)[0]
        
        # Save to database
        db.save_prediction(
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            sqft=sqft,
            age=age,
            location=location,
            condition=condition,
            predicted_price=prediction
        )
        
        # Display result
        st.success("✅ Prediction Complete!")
        
        # Show prediction in a nice box
        st.markdown("### Predicted Price")
        st.markdown(f"# ${prediction:,.0f}")
        
        # Show price breakdown
        with st.expander("💰 Price Breakdown Estimate"):
            base = 150000
            bed_value = bedrooms * 30000
            bath_value = bathrooms * 20000
            sqft_value = sqft * 100
            age_penalty = age * 1000
            
            breakdown = pd.DataFrame({
                'Component': [
                    'Base Price',
                    f'{bedrooms} Bedrooms',
                    f'{bathrooms} Bathrooms',
                    f'{sqft:,} Square Feet',
                    f'{age} Years Old (penalty)',
                    'Location Adjustment',
                    'Condition Adjustment'
                ],
                'Value': [
                    f'${base:,}',
                    f'+${bed_value:,}',
                    f'+${bath_value:,}',
                    f'+${sqft_value:,}',
                    f'-${age_penalty:,}',
                    f'×{1.3 if location=="Urban" else 1.1 if location=="Suburban" else 0.9}',
                    f'×{1.2 if condition=="Excellent" else 1.1 if condition=="Good" else 1.0 if condition=="Fair" else 0.85}'
                ]
            })
            
            st.table(breakdown)
        
        # Comparison
        stats = db.get_statistics()
        if stats['count'] > 1:
            avg_price = stats['avg_price']
            diff = prediction - avg_price
            diff_pct = (diff / avg_price) * 100
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Your Prediction", f"${prediction:,.0f}")
            with col2:
                st.metric("Average Price", f"${avg_price:,.0f}")
            with col3:
                st.metric("Difference", f"${abs(diff):,.0f}", 
                         f"{diff_pct:+.1f}%")

# ============================================================================
# TAB 2: PREDICTION HISTORY
# ============================================================================

with tab2:
    st.header("Prediction History")
    
    # Get statistics
    stats = db.get_statistics()
    
    if stats['count'] == 0:
        st.info("📝 No predictions yet. Make your first prediction in the 'Make Prediction' tab!")
    else:
        # Show stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Predictions", stats['count'])
        with col2:
            st.metric("Average Price", f"${stats['avg_price']:,.0f}")
        with col3:
            st.metric("Lowest Price", f"${stats['min_price']:,.0f}")
        with col4:
            st.metric("Highest Price", f"${stats['max_price']:,.0f}")
        
        st.divider()
        
        # Number of records to show
        num_records = st.slider("Number of records to display", 5, 50, 10)
        
        # Get recent predictions
        recent_df = db.get_recent_predictions(num_records)
        
        if not recent_df.empty:
            # Format the dataframe
            display_df = recent_df.copy()
            display_df['predicted_price'] = display_df['predicted_price'].apply(lambda x: f"${x:,.0f}")
            display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
            
            # Rename columns for display
            display_df = display_df.rename(columns={
                'predicted_price': 'Price',
                'timestamp': 'Date & Time'
            })
            
            st.dataframe(
                display_df[['Date & Time', 'bedrooms', 'bathrooms', 'sqft', 
                           'age', 'location', 'condition', 'Price']],
                use_container_width=True,
                hide_index=True
            )
            
            # Download button
            csv = recent_df.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name="house_predictions.csv",
                mime="text/csv"
            )

# ============================================================================
# TAB 3: ANALYTICS
# ============================================================================

with tab3:
    st.header("Analytics Dashboard")
    
    stats = db.get_statistics()
    
    if stats['count'] < 3:
        st.info("📊 Make at least 3 predictions to see analytics!")
    else:
        # Get all predictions for charts
        all_predictions = db.get_all_predictions()
        
        # Price distribution
        st.subheader("📊 Price Distribution")
        fig_dist = px.histogram(
            all_predictions,
            x='predicted_price',
            nbins=20,
            title='Distribution of Predicted Prices',
            labels={'predicted_price': 'Predicted Price ($)'},
            color_discrete_sequence=['#1f77b4']
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Charts in columns
        col1, col2 = st.columns(2)
        
        with col1:
            # Price by location
            st.subheader("🗺️ Average Price by Location")
            location_df = db.get_predictions_by_location()
            
            if not location_df.empty:
                fig_location = px.bar(
                    location_df,
                    x='location',
                    y='avg_price',
                    title='Average Price by Location',
                    labels={'avg_price': 'Average Price ($)', 'location': 'Location'},
                    color='avg_price',
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig_location, use_container_width=True)
        
        with col2:
            # Price by bedrooms
            st.subheader("🛏️ Price by Bedrooms")
            bedroom_avg = all_predictions.groupby('bedrooms')['predicted_price'].mean().reset_index()
            
            fig_bedrooms = px.line(
                bedroom_avg,
                x='bedrooms',
                y='predicted_price',
                title='Average Price by Number of Bedrooms',
                labels={'predicted_price': 'Average Price ($)', 'bedrooms': 'Bedrooms'},
                markers=True
            )
            st.plotly_chart(fig_bedrooms, use_container_width=True)
        
        # Price trend over time
        st.subheader("📈 Price Predictions Over Time")
        all_predictions['timestamp'] = pd.to_datetime(all_predictions['timestamp'])
        
        fig_trend = px.scatter(
            all_predictions,
            x='timestamp',
            y='predicted_price',
            color='location',
            size='sqft',
            title='Price Predictions Timeline',
            labels={'predicted_price': 'Predicted Price ($)', 'timestamp': 'Date'},
            hover_data=['bedrooms', 'bathrooms', 'sqft', 'condition']
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("🔥 Feature Correlations")
        corr_features = ['bedrooms', 'bathrooms', 'sqft', 'age', 'predicted_price']
        corr_df = all_predictions[corr_features].corr()
        
        fig_corr = px.imshow(
            corr_df,
            title='Feature Correlation Heatmap',
            labels=dict(color="Correlation"),
            color_continuous_scale='RdBu',
            aspect='auto'
        )
        st.plotly_chart(fig_corr, use_container_width=True)

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.caption("🏠 House Price Predictor | Built with Streamlit, scikit-learn, and SQLite")
st.caption(f"Model Accuracy: {model_info['r2']*100:.2f}% | Trained on {model_info['training_samples']:,} samples")
