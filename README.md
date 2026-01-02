# House Price Prediction using Machine Learning.

## Overview:
This project predicts house prices based on structural and location-related features using a regression model.  
The focus is on understanding regression performance, error behavior, and feature importance.

---

## Dataset:-
The dataset contains the following features:

- **area_sqft**: Size of the house in square feet  
- **bedrooms**: Number of bedrooms  
- **age**: Age of the house (years)  
- **city_distance**: Distance from city center (km)  
- **price** (target): House price in INR  

Each row represents one house.

---

## Technologies Used:-
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Linear Regression  

---

## Project Phases:

### Phase 1: Data Understanding:-
- Created and inspected a structured housing dataset
- Verified data types and distributions

### Phase 2: Model Training:-
- Trained a Linear Regression model
- Predicted house prices on unseen data
- Evaluated using MAE and RMSE

### Phase 3: Model Evaluation:-
- Calculated R² score to measure explained variance
- Analyzed prediction errors
- Observed consistent relative error across price ranges

### Phase 4: Feature Importance:-
- Extracted regression coefficients
- Identified key price-driving factors such as bedrooms and age
- Discussed limitations due to correlated features

---

## Key Learnings:
- Regression models predict continuous values, not classes
- Error metrics must be interpreted relative to data scale
- High R² on small datasets can be misleading
- Feature importance requires contextual interpretation

---

## Limitations:-
- Small synthetic dataset
- Sensitive to feature correlation
- Not suitable for real-world deployment without more data

---

## Future Improvements:-
- Use a larger real-world dataset
- Apply feature scaling
- Try regularized regression models (Ridge, Lasso)
- Add visualizations
