import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

data_path = 'train.csv'

if os.path.exists(data_path):
    print("Loading actual Kaggle dataset (train.csv)...")
    df = pd.read_csv(data_path)
    
    # Calculate total bathrooms (FullBath + 0.5 * HalfBath)
    if 'FullBath' in df.columns and 'HalfBath' in df.columns:
        df['TotalBath'] = df['FullBath'] + 0.5 * df['HalfBath']
    elif 'FullBath' in df.columns:
        df['TotalBath'] = df['FullBath']
    else:
        df['TotalBath'] = 1 # Fallback
        
    # Standard column names for the Kaggle housing dataset
    features = ['GrLivArea', 'BedroomAbvGr', 'TotalBath']
    target = 'SalePrice'
    
    # Drop rows with missing values in these specific columns
    df = df.dropna(subset=features + [target])
else:
    print("train.csv not found in the current directory.")
    print("Please download it from: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data")
    print("For demonstration, I am generating a dummy dataset to test the model...")
    print("")
    
    # Generate dummy data mimicking house prices
    np.random.seed(42)
    n_samples = 500
    
    sq_ft = np.random.normal(1500, 500, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    
    # Simulate price 
    price = 50000 + (sq_ft * 150) + (bedrooms * 10000) + (bathrooms * 15000) + np.random.normal(0, 20000, n_samples)
    
    df = pd.DataFrame({
        'GrLivArea': sq_ft,
        'BedroomAbvGr': bedrooms,
        'TotalBath': bathrooms,
        'SalePrice': price
    })
    
    features = ['GrLivArea', 'BedroomAbvGr', 'TotalBath']
    target = 'SalePrice'

# Select Features and Target
X = df[features]
y = df[target]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("="*30)
print("Model Evaluation:")
print("="*30)
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (R2): {r2:.4f}")

print("")
print("Model Coefficients:")
for feature, coef in zip(features, model.coef_):
    print(f"- {feature}: ${coef:,.2f} per unit")
print(f"Intercept: ${model.intercept_:,.2f}")

# Plotting the predictions vs actual values
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue', edgecolor='k')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Sale Price ($)')
plt.ylabel('Predicted Sale Price ($)')
plt.title('Linear Regression: Actual vs Predicted Sale Price')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# Save the plot
plot_path = 'actual_vs_predicted.png'
plt.savefig(plot_path)
print("")
print(f"Saved prediction plot to: {plot_path}")
