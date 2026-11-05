#%%
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

#%%
# Load preprocessed arrays
data = np.load("honda_preprocessed.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Load preprocessing objects
preprocessing_objects = joblib.load(
    "honda_preprocessing_objects.pkl"
)

encoder = preprocessing_objects["encoder"]
x_scaler = preprocessing_objects["x_scaler"]
y_scaler = preprocessing_objects["y_scaler"]

# Check dimensions
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

#%%
# Set random seeds for reproducibility
random_seed = 42

keras.utils.set_random_seed(random_seed)

# Enable deterministic TensorFlow operations
tf.config.experimental.enable_op_determinism()

# %%
model = keras.Sequential([
    # Input layer
    layers.Input(shape=(X_train.shape[1],)),

    # One hidden layer
    layers.Dense(64, activation="relu"),

    # Output layer for regression
    layers.Dense(1, activation="linear")
])

# Display model architecture
model.summary()
# %%
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)
# %%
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
# %%
plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

# %%
# Evaluate training data
train_loss, train_mae = model.evaluate(
    X_train, y_train, verbose=0
)

# Evaluate validation data
val_loss, val_mae = model.evaluate(
    X_val, y_val, verbose=0
)

# Print results
print("Training MSE:", train_loss)
print("Training MAE:", train_mae)

print("\nValidation MSE:", val_loss)
print("Validation MAE:", val_mae)

# %%

# Predict validation data
y_val_pred_scaled = model.predict(X_val)

# Convert predictions back to MPG
y_val_pred = y_scaler.inverse_transform(
    y_val_pred_scaled
).ravel()

# Convert actual values back to MPG
y_val_actual = y_scaler.inverse_transform(
    y_val.reshape(-1, 1)
).ravel()

# Calculate validation R²
val_r2 = r2_score(y_val_actual, y_val_pred)

print("Validation R²:", val_r2)
print("Validation R² (%):", val_r2 * 100)

# %%
# Training MSE: 0.02909117005765438
# Training MAE: 0.09287594258785248

# Validation MSE: 0.04656065255403519
# Validation MAE: 0.1435668021440506

# Validation R²: 0.953857535606319
# Validation R² (%): 95.3857535606319