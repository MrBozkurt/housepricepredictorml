# US Real Estate Price Predictor

## Project Overview
This project is a machine learning regression pipeline that predicts state-level real estate prices based on historical housing data. It demonstrates advanced data wrangling techniques, including transforming complex wide-format time-series data into machine-readable formats, to predict median house prices with high accuracy.

## Tech Stack
* **Language:** Python
* **Data Processing:** Pandas (Melt, Feature Engineering)
* **Machine Learning:** Scikit-Learn (Random Forest Regressor, GridSearchCV)
* **Visualization:** Matplotlib, Seaborn

## Dataset
The dataset consists of US housing price data, tracking median sale prices across different states over a 12-year period (2008–2020). 

## Methodology
1. **Data Wrangling (Wide to Long):** Utilized Pandas `melt()` to transform 100+ columns of date-based pricing into a structured, longitudinal format suitable for machine learning.
2. **Feature Engineering:** Extracted `Year` and `Month` numeric features from raw text dates to allow the model to learn long-term economic trends and annual seasonality.
3. **Categorical Encoding:** Applied One-Hot Encoding (`get_dummies`) to translate categorical State names into numeric matrices.
4. **Hyperparameter Optimization:** Deployed `GridSearchCV` to test hundreds of parameter combinations for the `RandomForestRegressor`, systematically minimizing the Mean Absolute Error (MAE).
5. **Model Evaluation:** Visualized the model's accuracy using Matplotlib and Seaborn, comparing predicted prices against actual historical data.

## Key Results
* **Mean Absolute Error (MAE):** Optimized the model to predict home values within a highly accurate margin of error (~$2,208).
* **R-Squared:** Achieved an R² score of >0.99, demonstrating the model's strong ability to capture and explain historical pricing variance.

## Visualizations Included in this Repository
* **Overall Accuracy:** A scatter plot mapping Actual vs. Predicted prices, showing a tight grouping along the perfect-prediction baseline.
* **Time-Series Analysis:** A line chart overlaying the model's price predictions against the actual 12-year historical data for specific states.

## How to Run
1. Clone this repository.
2. Ensure `Sale_Prices_State.csv` is in the root directory.
3. Install dependencies: `pip install pandas scikit-learn matplotlib seaborn`
4. Run the script to generate the models and export the evaluation charts.


## Data Source & Attribution
The raw dataset used in this project is sourced from the [Zillow Housing Data Research](https://www.zillow.com/research/data/) page. 

**Disclaimer:** This project is strictly for educational purposes. All housing data, including the Zillow Home Value Index (ZHVI) and related metrics, are the sole property of Zillow, Inc. This project is not affiliated with, endorsed by, or sponsored by Zillow.