import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as plt


# Load the dataset
df = pd.read_csv('Sale_Prices_State.csv')
df = df.drop(columns=['Unnamed: 0', 'RegionID'])
df_long = pd.melt(
    df, 
    id_vars=['RegionName', 'SizeRank'], 
    var_name='Date', 
    value_name='Price'
)

# Clean the data
df_long = df_long.dropna(subset=['Price'])
df_long['Year'] = df_long['Date'].str.split('-').str[0].astype(int)
df_long['Month'] = df_long['Date'].str.split('-').str[1].astype(int)
df_ml = df_long.drop('Date', axis=1) # Drop the old text column

df = pd.get_dummies(df_ml, columns=['RegionName'], drop_first=True)

# Split the data into independent 'X' and dependent 'Y' variables
X = df.drop('Price', axis=1)
y = df['Price']

# Split the dataset into 75% Training set and 25% Testing set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestRegressor(n_estimators=100, random_state=42)

grid_search = GridSearchCV(
    estimator = model, 
    param_grid = {
        'n_estimators': [10, 50, 100, 200, 300]
    }, 
    cv = 5, 
    scoring = "neg_mean_absolute_error", 
    n_jobs = -1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: ${mae * 100000:,.2f}")
print(f"R-Squared Score: {r2:.2f}")



# Data visualization
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.6, color='blue')

# Draw the diagonal line (perfect prediction)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')

plt.title('Overall Accuracy: Actual vs Predicted Prices')
plt.xlabel('Actual Sale Price')
plt.ylabel('Predicted Sale Price')
plt.legend()
plt.show()

# Filter our original data to just get California
ca_mask = df_long['RegionName'] == 'California'

# Get the features, dates, and actual prices for California
ca_X = X[ca_mask]
ca_dates = df_long[ca_mask]['Date']
ca_actual = df_long[ca_mask]['Price']

# Make predictions just for California
ca_predicted = best_model.predict(ca_X)

plt.figure(figsize=(12, 6))
ca_dates = pd.to_datetime(ca_dates)
plt.plot(ca_dates, ca_actual, label='Actual Price', linewidth=3, color='black')
plt.plot(ca_dates, ca_predicted, label='Predicted Price', linewidth=2, color='orange', linestyle='--')

plt.title('California: Actual vs Predicted Prices')
plt.xlabel('Year')
plt.ylabel('Price')
plt.legend()
plt.show()