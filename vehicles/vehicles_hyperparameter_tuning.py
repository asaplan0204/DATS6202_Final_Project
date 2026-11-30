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

#%%
# Load preprocessed arrays
data = np.load("vehicles_preprocessed.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Load preprocessing objects
preprocessing_objects = joblib.load(
    "vehicles_preprocessing_objects.pkl"
)

encoder = preprocessing_objects["encoder"]
x_scaler = preprocessing_objects["x_scaler"]
y_scaler = preprocessing_objects["y_scaler"]



#%%
# Check dimensions
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

# to store results
model_results = pd.DataFrame(columns=[
    "Model",
    "Train MSE",
    "Val MSE",
    "Train MAE",
    "Val MAE",
    "Train R²",
    "Val R²"
])

# Linear regression baseline
# #%%
# # Add intercept (constant)
# X_train_sm = sm.add_constant(X_train)

# # Train OLS regression
# linear_model = sm.OLS(
#     y_train,
#     X_train_sm
# ).fit()

# # Display regression summary
# print(linear_model.summary())


# #%%

# # Predict training data
# y_train_pred_scaled = linear_model.predict(X_train_sm)

# # Convert predictions back to MPG
# y_train_pred = y_scaler.inverse_transform(
#     np.asarray(y_train_pred_scaled).reshape(-1, 1)
# ).ravel()

# # Convert actual training values back to MPG
# y_train_actual = y_scaler.inverse_transform(
#     y_train.reshape(-1, 1)
# ).ravel()

# # Add intercept to validation data
# X_val_sm = sm.add_constant(X_val)

# # Predict standardized MPG
# y_val_pred_scaled = linear_model.predict(X_val_sm)

# # Convert predictions back to MPG
# y_val_pred = y_scaler.inverse_transform(
#     np.asarray(y_val_pred_scaled).reshape(-1, 1)
# ).ravel()

# # Convert actual values back to MPG
# y_val_actual = y_scaler.inverse_transform(
#     y_val.reshape(-1, 1)
# ).ravel()

# train_mse = mean_squared_error(y_train_actual, y_train_pred)
# train_mae = mean_absolute_error(y_train_actual, y_train_pred)
# train_r2 = r2_score(y_train_actual, y_train_pred)

# # Validation metrics
# val_mse = mean_squared_error(y_val_actual, y_val_pred)
# val_mae = mean_absolute_error(y_val_actual, y_val_pred)
# val_r2 = r2_score(y_val_actual, y_val_pred)

# # Print results
# print("Training MSE:", train_mse)
# print("Training MAE:", train_mae)
# print("Training R²:", train_r2)

# print("\nValidation MSE:", val_mse)
# print("Validation MAE:", val_mae)
# print("Validation R²:", val_r2)

# model_results.loc[len(model_results)] = [
#     "Linear Regression",
#     train_mse,
#     val_mse,
#     train_mae,
#     val_mae,
#     train_r2,
#     val_r2
# ]

# print(model_results.to_string(index=False))

# plt.figure(figsize=(8, 6))

# plt.scatter(
#     y_val_actual,
#     y_val_pred,
#     alpha=0.6
# )

# # Perfect prediction line
# plt.plot(
#     [y_val_actual.min(), y_val_actual.max()],
#     [y_val_actual.min(), y_val_actual.max()],
#     linestyle="--"
# )

# plt.xlabel("Actual MPG")
# plt.ylabel("Predicted MPG")
# plt.title("Linear Regression: Actual vs Predicted MPG")
# plt.grid(True)
# plt.show()


# Shallow Neural Network Regressor
# Number of perceptrons to test
#%%
neuron_options = [8, 16, 32, 64, 128]

# Store trained models and histories
nn_models = {}
nn_histories = []

# Enable deterministic operations
tf.config.experimental.enable_op_determinism()

# Loop through different hidden layer sizes
for n_neurons in neuron_options:

    print(f"\n{'='*50}")
    print(f"Training Neural Network with {n_neurons} Perceptrons")
    print(f"{'='*50}")

    # Set random seed for reproducibility
    keras.utils.set_random_seed(42)

    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(n_neurons, activation="relu"),
        layers.Dense(1, activation="linear")
    ])

    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # Save model and training history
    nn_models[n_neurons] = model
    nn_histories.append((n_neurons, history))

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title(f"Training vs Validation Loss ({n_neurons} Neurons)")
    plt.legend()
    plt.grid(True)
    plt.show()


    # Training predictions
    y_train_pred_scaled = model.predict(
        X_train, verbose=0
    )

    y_train_pred = y_scaler.inverse_transform(
        y_train_pred_scaled.reshape(-1, 1)
    ).ravel()

    y_train_actual = y_scaler.inverse_transform(
        y_train.reshape(-1, 1)
    ).ravel()

    # Validation predictions
    y_val_pred_scaled = model.predict(
        X_val, verbose=0
    )

    y_val_pred = y_scaler.inverse_transform(
        y_val_pred_scaled.reshape(-1, 1)
    ).ravel()

    y_val_actual = y_scaler.inverse_transform(
        y_val.reshape(-1, 1)
    ).ravel()

    # Training metrics
    train_mse = mean_squared_error(
        y_train_actual, y_train_pred
    )

    train_mae = mean_absolute_error(
        y_train_actual, y_train_pred
    )

    train_r2 = r2_score(
        y_train_actual, y_train_pred
    )

    # Validation metrics
    val_mse = mean_squared_error(
        y_val_actual, y_val_pred
    )

    val_mae = mean_absolute_error(
        y_val_actual, y_val_pred
    )

    val_r2 = r2_score(
        y_val_actual, y_val_pred
    )


    model_results.loc[len(model_results)] = [
        f"Neural Network ({n_neurons} Neurons)",
        train_mse,
        val_mse,
        train_mae,
        val_mae,
        train_r2,
        val_r2
    ]

    # Print metrics
    print(f"\nResults for {n_neurons} Neurons")

    print("Training MSE:", train_mse)
    print("Training MAE:", train_mae)
    print("Training R²:", train_r2)

    print("\nValidation MSE:", val_mse)
    print("Validation MAE:", val_mae)
    print("Validation R²:", val_r2)

model_results



# random forest

#%%
n_estimators_range = [1, 5, 10, 25, 50, 75, 100, 150, 200, 300, 500]

train_mse = []
val_mse = []

train_mae = []
val_mae = []

train_r2 = []
val_r2 = []

rf = RandomForestRegressor(
    n_estimators=1,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    warm_start=True,
    n_jobs=-1
)

for n in n_estimators_range:

    rf.set_params(n_estimators=n)
    rf.fit(X_train, y_train.ravel())

    # Predictions
    y_train_pred = rf.predict(X_train)
    y_val_pred = rf.predict(X_val)

    # Convert predictions back to MPG
    y_train_pred = y_scaler.inverse_transform(
        y_train_pred.reshape(-1, 1)
    ).ravel()

    y_val_pred = y_scaler.inverse_transform(
        y_val_pred.reshape(-1, 1)
    ).ravel()

    # Convert actual values back to MPG
    y_train_actual = y_scaler.inverse_transform(
        y_train.reshape(-1, 1)
    ).ravel()

    y_val_actual = y_scaler.inverse_transform(
        y_val.reshape(-1, 1)
    ).ravel()

    # Calculate MSE
    train_mse.append(mean_squared_error(y_train_actual, y_train_pred))
    val_mse.append(mean_squared_error(y_val_actual, y_val_pred))

    # Calculate MAE
    train_mae.append(mean_absolute_error(y_train_actual, y_train_pred))
    val_mae.append(mean_absolute_error(y_val_actual, y_val_pred))

    # Calculate R squared
    train_r2.append(r2_score(y_train_actual, y_train_pred))
    val_r2.append(r2_score(y_val_actual, y_val_pred))

# Plot
plt.figure(figsize=(10, 5))

plt.plot(
    n_estimators_range,
    train_mse,
    marker="o",
    label="Training MSE"
)

plt.plot(
    n_estimators_range,
    val_mse,
    marker="o",
    label="Validation MSE"
)

plt.xlabel("Number of Trees")
plt.ylabel("Mean Squared Error")
plt.title("Random Forest: Training vs Validation MSE")
plt.legend()
plt.grid(True)
plt.show()


for i, n in enumerate(n_estimators_range):

    print(f"\nNumber of Trees: {n}")

    print("Training MSE:", train_mse[i])
    print("Validation MSE:", val_mse[i])

    print("Training MAE:", train_mae[i])
    print("Validation MAE:", val_mae[i])

    print("Training R²:", train_r2[i])
    print("Validation R²:", val_r2[i])

    model_results.loc[len(model_results)] = [
        f"Random Forest ({n} Trees)",
        train_mse[i],
        val_mse[i],
        train_mae[i],
        val_mae[i],
        train_r2[i],
        val_r2[i]
    ]

model_results

#%%
model_results.to_csv(
    "vehicles_hyperparameter_results.csv",
    index=False
)

