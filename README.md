# Deep Learning for Predictive Maintenance (LSTM) ✈️

This project tackles a classic industrial data engineering problem: predicting exactly when a complex machine is going to fail based on raw, chronological sensor data. 

Instead of using standard 2D machine learning models that look at single snapshots in time, this repository uses a Deep Learning LSTM (Long Short-Term Memory) neural network to analyze rolling time-series data and predict the Remaining Useful Life (RUL) of NASA turbofan jet engines.

### The Engineering Pipeline
1. **Data Ingestion & Scaling:** Processed the official NASA CMAPSS dataset. Used `MinMaxScaler` to compress wildly different sensor readings (temperatures, vibrations, pressures) into a uniform 0-1 scale without losing the degradation curve shape.
2. **The "Sliding Window" 3D Matrix:** Standard ML models have amnesia. To give the network a memory, I wrote a custom pipeline to slice the flat dataset into overlapping 50-flight windows. This transformed the data into the strict 3D matrix `(Samples, Time Steps, Features)` required by LSTMs.
3. **Neural Network Architecture:** * Stacked LSTM layers to capture long-term degradation trends.
   * Implemented `Dropout(0.2)` layers as an anti-overfitting mechanism, forcing the network to learn the actual physical patterns rather than memorizing the training data.
   * Compiled with the Adam optimizer and Mean Squared Error (MSE) loss function.

### Results
The model successfully identifies the subtle inflection points where healthy engine noise transitions into permanent degradation. On completely unseen test engines, the LSTM accurately predicted the final run-to-failure countdown with an impressive margin of error, proving highly effective for real-world maintenance scheduling.

### Tech Stack
* **Deep Learning:** TensorFlow, Keras
* **Data Engineering:** Pandas, NumPy, Scikit-Learn
* **Visualization:** Matplotlib