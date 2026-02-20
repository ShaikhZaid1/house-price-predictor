# train_model.py - Machine Learning Model Training

"""
This script:
1. Generates sample housing data
2. Trains a machine learning model
3. Evaluates the model's accuracy
4. Saves the model for later use
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pickle
import os

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 60)
print("HOUSE PRICE PREDICTION - MODEL TRAINING")
print("=" * 60)

# ============================================================================
# STEP 1: GENERATE SAMPLE DATASET
# ============================================================================

print("\n📊 Step 1: Generating sample housing data...")

# Number of houses to generate
num_houses = 1000

# Generate features
data = {
    # Bedrooms: 1 to 6
    'bedrooms': np.random.randint(1, 7, num_houses),
    
    # Bathrooms: 1 to 4
    'bathrooms': np.random.randint(1, 5, num_houses),
    
    # Square footage: 500 to 4000
    'sqft': np.random.randint(500, 4001, num_houses),
    
    # Age of house: 0 to 50 years
    'age': np.random.randint(0, 51, num_houses),
    
    # Location: Urban, Suburban, Rural
    'location': np.random.choice(['Urban', 'Suburban', 'Rural'], num_houses),
    
    # Condition: Excellent, Good, Fair, Poor
    'condition': np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], num_houses),
}

# Create DataFrame
df = pd.DataFrame(data)

# ============================================================================
# STEP 2: CREATE TARGET VARIABLE (PRICE)
# ============================================================================

print("💰 Step 2: Calculating realistic house prices...")

# Base price
base_price = 150000

# Price formula (simplified but realistic):
# - Each bedroom adds $30,000
# - Each bathroom adds $20,000
# - Each sqft adds $100
# - Urban location adds 30%, Suburban adds 10%, Rural subtracts 10%
# - Excellent condition adds 20%, Good adds 10%, Fair adds 0%, Poor subtracts 15%
# - Each year of age subtracts $1,000

# Calculate price components
bedroom_value = df['bedrooms'] * 30000
bathroom_value = df['bathrooms'] * 20000
sqft_value = df['sqft'] * 100
age_penalty = df['age'] * 1000

# Location multiplier
location_multiplier = df['location'].map({
    'Urban': 1.3,
    'Suburban': 1.1,
    'Rural': 0.9
})

# Condition multiplier
condition_multiplier = df['condition'].map({
    'Excellent': 1.2,
    'Good': 1.1,
    'Fair': 1.0,
    'Poor': 0.85
})

# Calculate price
df['price'] = (
    base_price +
    bedroom_value +
    bathroom_value +
    sqft_value -
    age_penalty
) * location_multiplier * condition_multiplier

# Add some random noise (±10%)
noise = np.random.normal(0, df['price'] * 0.1)
df['price'] = df['price'] + noise

# Round to nearest thousand
df['price'] = (df['price'] / 1000).round() * 1000

print(f"✅ Generated {len(df)} houses")
print(f"   Price range: ${df['price'].min():,.0f} to ${df['price'].max():,.0f}")
print(f"   Average price: ${df['price'].mean():,.0f}")

# ============================================================================
# STEP 3: PREPARE DATA FOR MACHINE LEARNING
# ============================================================================

print("\n🔧 Step 3: Preparing data for ML...")

# Convert categorical variables to numbers (One-Hot Encoding)
# This is needed because ML models work with numbers, not text
df_encoded = pd.get_dummies(df, columns=['location', 'condition'], drop_first=True)

print(f"✅ Original features: {list(df.columns)}")
print(f"✅ Encoded features: {list(df_encoded.columns)}")

# Separate features (X) and target (y)
X = df_encoded.drop('price', axis=1)  # Everything except price
y = df_encoded['price']                # Only price

print(f"\n📐 Data shape:")
print(f"   Features (X): {X.shape}")
print(f"   Target (y): {y.shape}")

# ============================================================================
# STEP 4: SPLIT DATA INTO TRAINING AND TESTING SETS
# ============================================================================

print("\n✂️ Step 4: Splitting data (80% train, 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # 20% for testing
    random_state=42  # For reproducibility
)

print(f"✅ Training set: {len(X_train)} houses")
print(f"✅ Testing set: {len(X_test)} houses")

# ============================================================================
# STEP 5: TRAIN MACHINE LEARNING MODELS
# ============================================================================

print("\n🤖 Step 5: Training ML models...")

# Model 1: Linear Regression (Simple)
print("\n   Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

# Model 2: Random Forest (More Advanced)
print("   Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=100,  # Number of trees
    random_state=42,
    max_depth=10
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

print("✅ Models trained successfully!")

# ============================================================================
# STEP 6: EVALUATE MODELS
# ============================================================================

print("\n📊 Step 6: Evaluating model performance...")

def evaluate_model(name, predictions, actual):
    """Calculate and display model metrics"""
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions)
    
    print(f"\n{name}:")
    print(f"   MAE (Mean Absolute Error): ${mae:,.0f}")
    print(f"   RMSE (Root Mean Squared Error): ${rmse:,.0f}")
    print(f"   R² Score: {r2:.4f} ({r2*100:.2f}%)")
    
    return {'mae': mae, 'rmse': rmse, 'r2': r2}

lr_scores = evaluate_model("Linear Regression", lr_predictions, y_test)
rf_scores = evaluate_model("Random Forest", rf_predictions, y_test)

# Choose best model
if rf_scores['r2'] > lr_scores['r2']:
    best_model = rf_model
    best_name = "Random Forest"
    print(f"\n🏆 Best model: {best_name}")
else:
    best_model = lr_model
    best_name = "Linear Regression"
    print(f"\n🏆 Best model: {best_name}")

# ============================================================================
# STEP 7: SHOW SAMPLE PREDICTIONS
# ============================================================================

print("\n🔮 Step 7: Sample predictions...")

# Show first 5 test predictions
sample_df = pd.DataFrame({
    'Actual Price': y_test[:5].values,
    'Predicted Price': rf_predictions[:5],
    'Difference': y_test[:5].values - rf_predictions[:5]
})

print("\nFirst 5 test predictions:")
print(sample_df.to_string(index=False))

# ============================================================================
# STEP 8: SAVE MODEL AND DATA
# ============================================================================

print("\n💾 Step 8: Saving model and data...")

# Create directories if they don't exist
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# Save the best model
with open('models/price_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✅ Model saved to: models/price_model.pkl")

# Save feature names (important for predictions)
feature_names = list(X.columns)
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✅ Feature names saved to: models/feature_names.pkl")

# Save sample data for reference
df.to_csv('data/housing_data.csv', index=False)
print("✅ Sample data saved to: data/housing_data.csv")

# Save model info
model_info = {
    'model_type': best_name,
    'mae': rf_scores['mae'] if best_name == 'Random Forest' else lr_scores['mae'],
    'r2': rf_scores['r2'] if best_name == 'Random Forest' else lr_scores['r2'],
    'training_samples': len(X_train),
    'features': feature_names
}

with open('models/model_info.pkl', 'wb') as f:
    pickle.dump(model_info, f)
print("✅ Model info saved to: models/model_info.pkl")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE! 🎉")
print("=" * 60)
print(f"\n✅ Model trained on {len(X_train)} houses")
print(f"✅ Tested on {len(X_test)} houses")
print(f"✅ Model accuracy (R²): {rf_scores['r2']*100:.2f}%")
print(f"✅ Average prediction error: ${rf_scores['mae']:,.0f}")
print(f"\n📁 Files created:")
print(f"   - models/price_model.pkl (ML model)")
print(f"   - models/feature_names.pkl (feature list)")
print(f"   - models/model_info.pkl (model metadata)")
print(f"   - data/housing_data.csv (sample data)")
print(f"\n🚀 Ready to use in app.py!")
print("=" * 60)
