#%%
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score)
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import joblib
import os

#%%
# Load preprocessed arrays
data = np.load("vehicles_preprocessed.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Combine training and validation datasets
X_train_final = np.concatenate(
    [X_train, X_val],
    axis=0
)

y_train_final = np.concatenate(
    [y_train, y_val],
    axis=0
)

# Load preprocessing objects
preprocessing_objects = joblib.load(
    "vehicles_preprocessing_objects.pkl"
)

encoder = preprocessing_objects["encoder"]
x_scaler = preprocessing_objects["x_scaler"]
y_scaler = preprocessing_objects["y_scaler"]

print("Final Training:", X_train_final.shape)
print("Final Training Targets:", y_train_final.shape)

print("Testing:", X_test.shape)
print("Testing Targets:", y_test.shape)

# linear regression base line

# Add intercept
# X_train_final_sm = sm.add_constant(X_train_final)

# # Train final linear regression model
# final_linear_model = sm.OLS(
#     y_train_final,
#     X_train_final_sm
# ).fit()

# # Predict test data
# X_test_sm = sm.add_constant(X_test, has_constant="add")

# y_test_pred_scaled = final_linear_model.predict(
#     X_test_sm
# )

# # Convert predictions to MPG
# y_test_pred = y_scaler.inverse_transform(
#     np.asarray(y_test_pred_scaled).reshape(-1, 1)
# ).ravel()

# # Convert actual values to MPG
# y_test_actual = y_scaler.inverse_transform(
#     y_test.reshape(-1, 1)
# ).ravel()

# # linear regression test results
# test_mse = mean_squared_error(y_test_actual, y_test_pred)
# test_mae = mean_absolute_error(y_test_actual, y_test_pred)
# test_r2 = r2_score(y_test_actual, y_test_pred)

# # printing
# print("Linear Regression Final Test Results")
# print("Test MSE:", test_mse)
# print("Test MAE:", test_mae)
# print("Test R²:", test_r2)

# # saving to txt
# with open("vehicles_test_results.txt", "w") as f:
#     f.write("Linear Regression Test Results\n")
#     f.write(f"MSE: {test_mse}\n")
#     f.write(f"MAE: {test_mae}\n")
#     f.write(f"R2: {test_r2}\n")

# # saving to csv
# linear_results = pd.DataFrame({
#     "Model": ["Linear Regression"],
#     "Test MSE": [test_mse],
#     "Test MAE": [test_mae],
#     "Test R2": [test_r2]
# })

# linear_results.to_csv("vehicles_test_results.csv", index=False)

# plt.figure(figsize=(8, 6))

# plt.scatter(
#     y_test_actual,
#     y_test_pred,
#     alpha=0.6
# )

# # Perfect prediction line
# plt.plot(
#     [y_test_actual.min(), y_test_actual.max()],
#     [y_test_actual.min(), y_test_actual.max()],
#     linestyle="--"
# )

# plt.xlabel("Actual MPG")
# plt.ylabel("Predicted MPG")
# plt.title("Linear Regression: Actual vs Predicted MPG")
# plt.grid(True)
# plt.show()


# Shallow neural network 128 perceptrons hidden layer
#%%
# # Convert actual values to MPG
y_test_actual = y_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).ravel()

# Set random seeds for reproducibility
random_seed = 42

keras.utils.set_random_seed(random_seed)

# Enable deterministic TensorFlow operations
tf.config.experimental.enable_op_determinism()

# %%
model_nn = keras.Sequential([
    # Input layer
    layers.Input(shape=(X_train.shape[1],)),

    # One hidden layer
    layers.Dense(128, activation="relu"),

    # Output layer for regression
    layers.Dense(1, activation="linear")
])

# Display model architecture
model_nn.summary()
# %%
model_nn.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)
# %%

history_nn = model_nn.fit(
    X_train_final,
    y_train_final,
    epochs = 100,
    batch_size=32,
    verbose=1
)

# Test predictions
y_test_pred_scaled = model_nn.predict(
    X_test,
    verbose=0
)

y_test_pred = y_scaler.inverse_transform(
    y_test_pred_scaled.reshape(-1, 1)
).ravel()

# Calculate metrics
test_mse = mean_squared_error(
    y_test_actual, y_test_pred
)

test_mae = mean_absolute_error(
    y_test_actual, y_test_pred
)

test_r2 = r2_score(
    y_test_actual, y_test_pred
)

print("Test MSE:", test_mse)
print("Test MAE:", test_mae)
print("Test R²:", test_r2)

with open("vehicles_test_results.txt", "a") as f:
    f.write("\n\nNeural Network Regression Test Results\n")
    f.write(f"MSE: {test_mse}\n")
    f.write(f"MAE: {test_mae}\n")
    f.write(f"R2: {test_r2}\n")


nn_results = pd.DataFrame({
    "Model": ["Neural Network Regression"],
    "Test MSE": [test_mse],
    "Test MAE": [test_mae],
    "Test R2": [test_r2]
})

nn_results.to_csv(
    "vehicles_test_results.csv",
    index=False
)

# Random Forest Regressor
#%%
model_rf = RandomForestRegressor(
    n_estimators=150,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

# Train using combined training and validation data
model_rf.fit(
    X_train_final,
    y_train_final.ravel()
)

# Predict test data
y_test_pred_scaled = model_rf.predict(X_test)

# Convert predictions to MPG
y_test_pred = y_scaler.inverse_transform(
    y_test_pred_scaled.reshape(-1, 1)
).ravel()


test_mse = mean_squared_error(y_test_actual, y_test_pred)
test_mae = mean_absolute_error(y_test_actual, y_test_pred)
test_r2 = r2_score(y_test_actual, y_test_pred)

print("Random Forest Regression Final Test Results")
print("Test MSE:", test_mse)
print("Test MAE:", test_mae)
print("Test R²:", test_r2)

with open("vehicles_test_results.txt", "a") as f:
    f.write("\n\nRandom Forest Regression Test Results\n")
    f.write(f"MSE: {test_mse}\n")
    f.write(f"MAE: {test_mae}\n")
    f.write(f"R2: {test_r2}\n")

rf_results = pd.DataFrame({
    "Model": ["Random Forest Regression"],
    "Test MSE": [test_mse],
    "Test MAE": [test_mae],
    "Test R2": [test_r2]
})

rf_results.to_csv(
    "vehicles_test_results.csv",
    mode="a",
    header=False,
    index=False
)

os.makedirs("models", exist_ok=True)

# Save trained Random Forest
joblib.dump(
    model_rf,
    "models/random_forest_model.pkl"
)

# Save preprocessing objects
joblib.dump(
    {
        "encoder": encoder,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler
    },
    "models/vehicles_preprocessing_objects.pkl"
)
