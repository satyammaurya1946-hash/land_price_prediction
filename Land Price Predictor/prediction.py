import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# Dataset
data = {
    "Area": [800, 1000, 1200, 1500, 1800, 2000],
    "Location": [0, 0, 1, 1, 2, 2],   # 0=Rural, 1=City, 2=Prime
    "Price": [20, 25, 40, 50, 70, 85]  # Price in Lakhs
}

# Create DataFrame
df = pd.DataFrame(data)

print(df)

# Features and Target
X = df[["Area", "Location"]]
y = df["Price"]

# Create Model
model = DecisionTreeRegressor()

# Train Model
model.fit(X, y)

# -------- User Input --------
area = int(input("Enter Area (sq ft): "))
location = int(input("Enter Location (0=Rural, 1=City, 2=Prime): "))

# Prediction
new_data = pd.DataFrame({
    "Area": [area],
    "Location": [location]
})

prediction = model.predict(new_data)

print(f"\nPredicted House Price: ₹{prediction[0]:.2f} Lakhs")

# Model Score
print("Model Score:", model.score(X, y))