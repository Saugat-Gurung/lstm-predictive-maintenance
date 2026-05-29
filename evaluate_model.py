import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# 1. Re-create the Scaler using Training Data 
# (We must scale the test data using the exact same math we used for training)
cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3']
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
cols.extend(sensor_cols)

print("Calibrating sensors...")
df_train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=cols)
scaler = MinMaxScaler()
scaler.fit(df_train[sensor_cols])

# 2. Load and Scale the Test Data
print("Loading NASA test data...")
df_test = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=cols)
df_test[sensor_cols] = scaler.transform(df_test[sensor_cols])

# 3. Extract the Final 50 Flights for each Test Engine
sequence_length = 50
X_test_sequences = []
test_engine_ids = df_test['engine_id'].unique()

for engine_id in test_engine_ids:
    engine_data = df_test[df_test['engine_id'] == engine_id]
    features = engine_data[sensor_cols].values
    
    # We only want the very last 'window' (50 flights) to make our final prediction
    if len(features) >= sequence_length:
        X_test_sequences.append(features[-sequence_length:])
    else:
        # If an engine somehow has less than 50 flights, we pad the beginning with zeros
        pad = np.zeros((sequence_length - len(features), 21))
        X_test_sequences.append(np.concatenate((pad, features)))

# Convert to the strict 3D array
X_test = np.array(X_test_sequences)

# 4. Load the Answer Key and the Trained AI
print("Loading Ground Truth and AI Model...")
y_true = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])
model = load_model('lstm_engine_model.keras')

# 5. Make Predictions!
print("Running AI predictions...")
y_pred = model.predict(X_test)

# 6. Visualize the Results
plt.figure(figsize=(14, 6))
# Plot the real answers in Blue
plt.plot(y_true['RUL'].values, label='Actual Remaining Flights (NASA)', color='blue', marker='o', alpha=0.6)
# Plot our AI's guesses in Red
plt.plot(y_pred, label='AI Predicted Flights', color='red', marker='x', alpha=0.8)

plt.title('Final Exam: AI Predictions vs Actual Jet Engine Failures')
plt.xlabel('Engine Number (1 to 100)')
plt.ylabel('Remaining Useful Life (Flights)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)

# Save the graph for your portfolio
plt.savefig('data/final_evaluation.png', dpi=300, bbox_inches='tight')
print("\n✅ Evaluation complete! Graph saved to 'data/final_evaluation.png'")

# Show the graph on screen
plt.show()