# Advanced Sales Forecasting System for Big Mart Outlets using Machine Learning Ensemble

## Overview

This project builds a machine learning pipeline to predict **Item_Outlet_Sales** — the sales of individual products across various Big Mart retail outlets — using historical sales data. It combines thorough exploratory data analysis, advanced feature engineering, hyperparameter optimization, and a stacking ensemble of multiple regression models to produce accurate, production-ready sales forecasts.

## Dataset

- **`Train.csv`** — historical sales data with the target variable `Item_Outlet_Sales`
- **`Test.csv`** — outlet/product records requiring sales predictions

**Key columns:**
- Product info: `Item_Identifier`, `Item_Weight`, `Item_Fat_Content`, `Item_Visibility`, `Item_Type`, `Item_MRP`
- Store info: `Outlet_Identifier`, `Outlet_Establishment_Year`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type`
- Target: `Item_Outlet_Sales`

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Structural checks: `.head()`, `.info()`, `.describe()`, missing value counts
- Distribution analysis: histograms, KDE plots, box plots, violin plots for numeric features
- Categorical analysis: value counts, count plots, and pie charts for `Item_Fat_Content`, `Item_Type`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type`
- Relationship analysis: scatter plots of numeric features vs. target (with `Outlet_Type` hue), correlation heatmap, and Outlet Size vs. Sales bar plot

### 2. Outlier Detection & Removal
- IQR-based outlier detection function (1.5×IQR bounds)
- Applied to `Item_Visibility` (train + test) and `Item_Outlet_Sales` (train only), with before/after box plot comparisons

### 3. Data Cleaning & Feature Engineering
- **Missing values:** `Outlet_Size` imputed with mode, `Item_Weight` imputed with mean
- **Data correction:** standardized inconsistent `Item_Fat_Content` labels (`LF`, `low fat` → `Low Fat`, etc.)
- **New features:**
  - `Outlet_Age` = current year − `Outlet_Establishment_Year`
  - Encoded `Outlet_Size` (Small/Medium/High → 1/2/3) and `Outlet_Location_Type`
  - `Item_Identifier_Categories` extracted from the first 2 characters of `Item_Identifier`

### 4. Enhanced (Advanced) Feature Engineering
A custom `AdvancedFeatureEngineer` class adds:
- **Product features:** `Item_Visibility_Ratio` (visibility relative to item-type average), `Weight_MRP_Ratio`, `Price_Category` (quartile-based: Budget/Regular/Premium/Luxury)
- **Interaction features:** `Outlet_Type_Visibility`, `MRP_Weight_Interaction`
- **Statistical features:** `Item_Avg_Sales` (historical average sales per item, mapped to test set with global-mean fallback)

### 5. Encoding
- Label encoding for ordinal features: `Item_Fat_Content`, `Outlet_Type`, `Outlet_Location_Type`
- One-hot encoding for nominal features: `Item_Type`, `Item_Identifier_Categories`, `Outlet_Identifier`, `Price_Category`
- Train/test columns aligned via reindexing

### 6. Target Transformation
- Checked target skewness on raw `Item_Outlet_Sales`
- Applied **log1p** and **Box-Cox** transformations to reduce skew
- Log-transformed target used for model training

### 7. Hyperparameter Optimization (Optuna)
Automated tuning (20–30 trials each) for:
- XGBoost
- Random Forest
- SVR
- KNN

### 8. Model Training
Models trained and evaluated with 5-fold cross-validation:
- Linear Regression, Ridge, Lasso, ElasticNet
- Random Forest (Optuna-tuned)
- XGBoost (Optuna-tuned)
- SVR (Optuna-tuned, scaled features)
- KNN (Optuna-tuned, scaled features)

### 9. Stacking Ensemble
- Base models: Random Forest, XGBoost, SVR, KNN
- Meta-model: Ridge Regression
- 5-fold cross-validated stacking regressor combining all base model predictions

### 10. Model Evaluation & Comparison
- Metrics: Train/Validation RMSE, Train/Validation R², CV R² mean & std
- Interactive Plotly visualizations: model comparison bar chart, feature importance (Random Forest), actual vs. predicted scatter plot, residual distribution and Q-Q plot
- Final model ranking by CV R² score, with the best model automatically selected

### 11. Final Predictions & Model Export
- Best model used to generate predictions on `Test.csv`
- Predictions saved to `BigMart_Predictions_Enhanced.csv`
- Best model serialized to a `.pkl` file
- Full results summary written to `BigMart_Results_Summary.txt`

## Repository Structure

```
├── Advanced_Sales_Forecasting_System_for_Big_Mart_Outlets_using_Machine_Learning_Ensemble.ipynb
├── Train.csv                                  # Training data (with target)
├── Test.csv                                   # Test data (to be predicted)
├── BigMart_Predictions_Enhanced.csv           # Final predictions (generated)
├── BigMart_Best_Model_<ModelName>.pkl         # Serialized best model (generated)
├── BigMart_Results_Summary.txt                # Full results log (generated)
└── README.md
```

## Requirements

```
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
xgboost
optuna
scipy
```

## How to Run

1. Place `Train.csv` and `Test.csv` in the working directory.
2. Run the notebook cells sequentially:
   - EDA → Outlier Detection → Feature Engineering → Encoding → Target Transformation → Train/Test Split → Hyperparameter Optimization → Model Training → Stacking Ensemble → Evaluation → Final Predictions
3. Outputs generated automatically:
   - `BigMart_Predictions_Enhanced.csv`
   - `BigMart_Best_Model_<ModelName>.pkl`
   - `BigMart_Results_Summary.txt`

## Key Highlights

- Combines **classical EDA** with **advanced automated feature engineering**
- Uses **Optuna** for systematic hyperparameter search rather than manual tuning
- Includes both **individual models** and a **stacking ensemble** for improved accuracy
- Provides **interactive Plotly dashboards** for model diagnostics (feature importance, residuals, prediction accuracy)
- End-to-end pipeline: raw data → cleaned data → engineered features → tuned models → ensemble → exported predictions & model artifact

## Future Work

- Incorporate additional external features (e.g., seasonality, promotions)
- Try deep learning approaches (e.g., TabNet, neural network regressors)
- Deploy the saved model (`.pkl`) behind an API for real-time sales prediction
