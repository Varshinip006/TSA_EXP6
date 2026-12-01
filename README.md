# Ex.No: 6               HOLT WINTERS METHOD
### Date: 02-12-2026
### Name: Priya Varshini P
### Reg No.: 212224240119


### AIM:

To implement the Holt-Winters Exponential Smoothing Method to analyze time series data, identify trends and seasonal patterns, and predict future product prices using Python.


### DATASET USED:

myntra_dataset_ByScraping.csv

### SOFTWARE REQURIED:

Google Colab


### ALGORITHM:

1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions

    
### PROGRAM:
```


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose

# Step 1: Load the dataset and perform data exploration
data = pd.read_csv('/content/myntra_dataset_ByScraping.csv')

data.head()

# Step 2: Select price column and remove missing values
data['price'] = pd.to_numeric(data['price'], errors='coerce')
data = data.dropna(subset=['price'])

price_data = data['price'].reset_index(drop=True)

# Step 3: Scale the data and check for seasonality
scaler = MinMaxScaler()

scaled_data = pd.Series(
    scaler.fit_transform(price_data.values.reshape(-1, 1)).flatten()
)

scaled_data = scaled_data + 1

scaled_data.plot(title='Scaled Product Prices')
plt.show()

# Step 4: Perform seasonal decomposition
decomposition = seasonal_decompose(
    scaled_data,
    model='additive',
    period=12
)

decomposition.plot()
plt.show()

# Step 5: Split test and train data
train_data = scaled_data[:int(len(scaled_data) * 0.8)]
test_data = scaled_data[int(len(scaled_data) * 0.8):]

# Step 6: Create and train Holt-Winters model
model_add = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

# Step 7: Predict test data
test_predictions_add = model_add.forecast(
    steps=len(test_data)
)

# Step 8: Visual evaluation
ax = train_data.plot()
test_predictions_add.plot(ax=ax)
test_data.plot(ax=ax)

ax.legend([
    'train_data',
    'test_predictions_add',
    'test_data'
])

ax.set_title('Visual Evaluation')
plt.show()

# Step 9: Evaluate the model
mae = mean_absolute_error(test_data, test_predictions_add)

mse = mean_squared_error(test_data, test_predictions_add)

rmse = np.sqrt(mse)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# Step 10: Create the final model using complete data
final_model = ExponentialSmoothing(
    scaled_data,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

# Step 11: Predict future data
final_predictions = final_model.forecast(
    steps=int(len(scaled_data) / 4)
)

# Convert predictions back to original price scale
final_predictions = scaler.inverse_transform(
    (final_predictions.values - 1).reshape(-1, 1)
).flatten()

# Step 12: Plot final predictions
plt.figure(figsize=(12, 6))

plt.plot(price_data.values, label='Original Product Prices')

plt.plot(
    range(len(price_data), len(price_data) + len(final_predictions)),
    final_predictions,
    label='Future Predictions',
    color='red'
)

plt.xlabel('Product Index')
plt.ylabel('Price (₹)')
plt.title('Holt-Winters Price Prediction')
plt.legend()
plt.show()

```

### OUTPUT:


TEST_PREDICTION

<img width="691" height="552" alt="image" src="https://github.com/user-attachments/assets/d3167c49-6b59-477d-8860-e6ca9dad4cfe" />


<img width="782" height="597" alt="image" src="https://github.com/user-attachments/assets/447d716c-523e-4cea-abae-9274deb0eafe" />


<img width="683" height="547" alt="image" src="https://github.com/user-attachments/assets/2dc05e91-bfca-45c6-ac47-87f1111f83ed" />



FINAL_PREDICTION

<img width="1283" height="752" alt="image" src="https://github.com/user-attachments/assets/75dd4159-c0a4-4809-941e-59af51f3bb47" />


### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
