import numpy as np 
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. Load the data
cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3']
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
cols.extend(sensor_cols)

print("Loading training data...")
df_train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=cols)

# 2. Calculate RUL (The Countdown)
max_cycles = pd.DataFrame(df_train.groupby('engine_id')['cycle'].max()).reset_index()
max_cycles.columns = ['engine_id', 'max_cycle']
df_train = df_train.merge(max_cycles, on=['engine_id'], how='left')
df_train['RUL'] = df_train['max_cycle'] - df_train['cycle']
df_train.drop('max_cycle', axis=1, inplace=True)

# 3. Normalize the Sensor Data (Squish between 0 and 1)
print("Normalizing sensor readings...")
# We only want to scale the 21 sensor columns, not the engine ID or the RUL!
scaler = MinMaxScaler()
df_train[sensor_cols] = scaler.fit_transform(df_train[sensor_cols])

# Print the first 5 rows of the newly squished sensor data
print("\nSuccess! Here are the scaled sensors for Engine 1 (Notice they are all between 0 and 1):")
print(df_train[['engine_id', 'cycle', 'sensor_2', 'sensor_3', 'sensor_4']].head(5))

# 4. The Sliding Window Function
print("Slicing data into 50-flight sliding windows...")

sequence_length = 50
X_train_sequences = []
y_train_labels = []

# Loop through each engine one by one
for engine_id in df_train['engine_id'].unique():
    # Grab just the rows for this specific engine
    engine_data = df_train[df_train['engine_id'] == engine_id]
    
    # Isolate just the 21 sensor columns as our features (X)
    features = engine_data[sensor_cols].values
    
    # Isolate the RUL column as our answer key (y)
    labels = engine_data['RUL'].values
    
    # Slice the data into overlapping windows of 50 flights
    for i in range(len(features) - sequence_length + 1):
        # The window of 50 flights
        X_train_sequences.append(features[i : i + sequence_length])
        # The exact RUL at the END of this 50-flight window
        y_train_labels.append(labels[i + sequence_length - 1])

# Convert our lists into the strict 3D NumPy arrays the AI requires
X_train = np.array(X_train_sequences)
y_train = np.array(y_train_labels)

print("\nData Engineering Complete! Here are the final AI-ready shapes:")
print(f"X_train shape: {X_train.shape} -> (Total Windows, Flights per Window, Sensors)")
print(f"y_train shape: {y_train.shape} -> (Total Windows,)")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

print("\nInitializing Neural Network Architecture...")

# 1. Start with a blank sequential model (a linear stack of layers)
model = Sequential()

# 2. Add the first LSTM Memory Layer
# return_sequences=True means it passes the 3D movie to the next layer, not just a flat summary
model.add(LSTM(units=50, return_sequences=True, input_shape=(sequence_length, 21)))

# 3. Add a Dropout Layer (The Anti-Cheating mechanism)
# This randomly turns off 20% of the neurons during training so the network doesn't just memorize the answers
model.add(Dropout(0.2))

# 4. Add the second LSTM Layer
# return_sequences=False because we are done with the movie and just want a final conclusion
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))

# 5. Add the Output Layer (Dense)
# units=1 because we only want it to spit out a single number at the end: The Remaining Useful Life
model.add(Dense(units=1))

# 6. Compile the brain
# optimizer='adam' is the algorithm that updates the weights
# loss='mean_squared_error' tells the AI to heavily penalize guesses that are far away from the true RUL
model.compile(optimizer='adam', loss='mean_squared_error')

print("Network compiled successfully! Here is the blueprint:")
model.summary()

# 7. Train the Neural Network
print("\nCommencing Training Phase (This may take a minute or two)...")

# We fit the model to our 3D data cube
history = model.fit(
    X_train, y_train,
    epochs=20,          # The AI will read through the entire dataset 20 times
    batch_size=64,      # It will look at 64 windows at a time before updating its brain
    validation_split=0.1, # We hold back 10% of the data to test it secretly during training
    verbose=1
)

# 8. Save the completed brain to your hard drive
model.save('lstm_engine_model.keras')
print("\n✅ Training complete! Model saved as 'lstm_engine_model.keras'.")