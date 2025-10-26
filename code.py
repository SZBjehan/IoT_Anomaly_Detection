# %%
# importing the necessary libraries
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

import matplotlib.pyplot as plt
import plotly
import plotly.graph_objects as go
from sklearn.model_selection import TimeSeriesSplit

# %%
# reading the dataset
df=pd.read_csv("dataset_final.csv")
df.head()

# %%
df.dtypes


# %%
print(df.columns)
print(df.shape)

# %%
df['Time'] = pd.to_datetime(df['Time'], unit='s')

# Set 'Time' column as index
df.set_index('Time', inplace=True)

# Display basic statistics of the dataset
df.head()

# %%
plt.figure(figsize=(15, 10))
for i, col in enumerate(df.columns):
    plt.subplot(len(df.columns), 1, i + 1)
    plt.plot(df.index, df[col], marker='.', linestyle='-')
    plt.title(col)
    plt.xlabel('Time')
    plt.ylabel(col)
    plt.grid(True)
plt.tight_layout()
plt.savefig('dataset_visualization.png')
plt.show()

# %%
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed

# %%


# %%


# %% [markdown]
# Data Normalization

# %%
scaler = MinMaxScaler()
df_normalized = scaler.fit_transform(df.values)
df.head()

# %%
print(df_normalized.shape)
print(df.shape)

# %%
# Define sequence length
sequence_length = 10

# Create sequences of data
def create_sequences(data, sequence_length):
    X = []
    for i in range(len(data) - sequence_length + 1):
        X.append(data[i:i+sequence_length])
    return np.array(X)

# Create sequences for training
X_train = create_sequences(df_normalized, sequence_length)

# %%
from sklearn.model_selection import train_test_split

# Split the normalized sequences into training and validation sets
X_train, X_val = train_test_split(X_train, test_size=0.2, shuffle=True, random_state=42)

print("Shape of X_train:", X_train.shape)
print("Shape of X_val:", X_val.shape)

# %%


# %%


# %% [markdown]
# LSTM Models

# %%
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    LSTM(64, return_sequences=False),  # Output only the last time step
    RepeatVector(X_train.shape[1]),  # Repeat the output across all time steps
    LSTM(64, return_sequences=True),
    LSTM(32, return_sequences=True),
    Dense(X_train.shape[2])  # Output layer with the same number of features as input
])

# Compile the model
model.compile(loss='mse', optimizer='adam') 

# %%
history = model.fit(X_train, X_train, epochs=50, batch_size=32, validation_data=(X_val, X_val))

# %%
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('Model.png')
plt.show()

# %%
# Generate predictions for training and validation sets
train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)

# %%
# Calculate reconstruction error for training and validation sets
train_reconstruction_error = np.mean(np.square(X_train - train_predictions), axis=(1, 2))
val_reconstruction_error = np.mean(np.square(X_val - val_predictions), axis=(1, 2))

# %%


# %%
def visualize_anomalies(sensor_data, anomalies, sensor_name):
    plt.figure(figsize=(15, 6))
    plt.plot(sensor_data, color='blue')
    anomalies_reshaped = np.tile(train_anomalies, (X_train.shape[0] // train_anomalies.shape[0], 1))
    print(anomalies.shape)
    print(sensor_data.shape)
    # Highlight anomalies with a different color or marker
    anomaly_indices = np.where(anomalies)[0]
    anomaly_indices_repeated = np.repeat(anomaly_indices, sensor_data.shape[1])
    print(anomaly_indices)
    plt.scatter(anomaly_indices_repeated, sensor_data[anomalies], label='Anomalies', color='red', marker='o')
    
    plt.title('Sensor Data with Anomalies')
    plt.xlabel('Time')
    plt.ylabel('Sensor Reading')
    plt.legend()
    plt.grid(True)
    plt.savefig(sensor_name+'.png')
    plt.show()

# %%
sensor_names = ['Temperature', 'Humidity', 'Air Quality', 'Light', 'Loudness']

for i, sensor_name in enumerate(sensor_names):
    # Calculate reconstruction error for training and validation sets
    train_reconstruction_error = np.mean(np.square(X_train - train_predictions), axis=(1, 2))
    val_reconstruction_error = np.mean(np.square(X_val - val_predictions), axis=(1, 2))
    
    # Calculate mean and standard deviation of reconstruction error for training set
    mean_reconstruction_error = np.mean(train_reconstruction_error)
    std_reconstruction_error = np.std(train_reconstruction_error)

    # Set threshold as mean + 3 * standard deviation
    threshold = np.percentile(train_reconstruction_error, 99)
    
    # Detect anomalies in training set for current sensor
    train_anomalies = train_reconstruction_error > threshold

    # Detect anomalies in validation set for current sensor
    val_anomalies = val_reconstruction_error > threshold
    print(set(train_anomalies))
    visualize_anomalies(X_train[:, :, i], train_anomalies,sensor_name)
    # You can plot the original sensor data and highlight the anomalies using a different color or marker

# %%
from sklearn.metrics import mean_squared_error

# Calculate reconstruction error for training and validation sets
train_reconstruction_error = np.mean(np.square(X_train - train_predictions), axis=(1, 2))
val_reconstruction_error = np.mean(np.square(X_val - val_predictions), axis=(1, 2))

# Calculate MSE for normal and anomalous samples separately
normal_train_mse = train_reconstruction_error[~train_anomalies]
anomalous_train_mse = train_reconstruction_error[train_anomalies]

normal_val_mse = val_reconstruction_error[~val_anomalies]
anomalous_val_mse = val_reconstruction_error[val_anomalies]

# Print mean MSE for normal and anomalous samples
print("Mean MSE for Normal Training Samples:", np.mean(normal_train_mse))
print("Mean MSE for Anomalous Training Samples:", np.mean(anomalous_train_mse))

print("Mean MSE for Normal Validation Samples:", np.mean(normal_val_mse))
print("Mean MSE for Anomalous Validation Samples:", np.mean(anomalous_val_mse))


