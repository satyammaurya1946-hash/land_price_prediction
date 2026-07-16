# Land Price Predictor

ML-based land price prediction using area and location features (Python, scikit-learn).

## Overview

This project predicts land/house prices based on:
- **Area** (in square feet)
- **Location type** (0 = Rural, 1 = City/Urban, 2 = Prime)

A regression model is trained on sample price data to learn the relationship between these features and price (in Lakhs ₹), then predicts a price for any new area/location combination entered by the user.

## Tech Stack

- **Python 3**
- **pandas** — data handling
- **scikit-learn** — machine learning (`DecisionTreeRegressor`, `LogisticRegression`)
- **Jupyter Notebook** — experimentation and analysis

## How It Works

1. Load the dataset into a pandas DataFrame.
2. Split into features (`Area`, `Location`) and target (`Price`).
3. Train a regression model on the data.
4. Accept user input for area and location type.
5. Predict and display the estimated price, along with the model's training score.

## Usage

```bash
python land_price_predectior.py
```

You'll be prompted to enter:
```
Enter Area (sq ft): 1300
Enter Location (0=Rural, 1=City, 2=Prime): 1
```

Output:
```
Predicted House Price: ₹XX.XX Lakhs
Model Score: 1.0
```

## Project Status / Notes

- This is a learning/practice project using a small sample dataset, so predictions are illustrative rather than production-accurate.
- Future improvements could include:
  - Training on a larger, real-world dataset
  - Adding more features (e.g., proximity to city center, amenities, connectivity)
  - Trying other models (Linear Regression, Random Forest) and comparing performance
  - Splitting data into train/test sets for proper evaluation
