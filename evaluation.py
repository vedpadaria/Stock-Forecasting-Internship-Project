import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse

from evaluation import evaluate

# Example usage in analysis (not web)
mae, rmse = evaluate(actual_values, predicted_values)
print("MAE:", mae)
print("RMSE:", rmse)
