import pandas as pd
import matplotlib.pyplot as plt

# 1. Define the column headers (the NASA file doesn't have them)
cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3']
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
cols.extend(sensor_cols)

# 2. Load the training data into a Pandas DataFrame
print("Loading NASA training data...")
df_train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=cols)

# 3. Isolate the data for just Engine #1
engine_1 = df_train[df_train['engine_id'] == 1]
total_cycles = engine_1['cycle'].max()
print(f"Engine #1 flew for {total_cycles} cycles before total failure.")

# 4. Graph a specific sensor (Sensor 2: Low-Pressure Compressor Temperature)
plt.figure(figsize=(10, 5))
plt.plot(engine_1['cycle'], engine_1['sensor_2'], marker='.', color='red', linewidth=1)

# Add titles and labels to make it look professional
plt.title('Engine 1: Compressor Temperature Degradation Over Time')
plt.xlabel('Flight Cycle (Time ->)')
plt.ylabel('Sensor 2 Reading (Temperature)')
plt.grid(True, linestyle='--', alpha=0.7)

# Save the graph as a high-resolution PNG image inside your data folder
plt.savefig('data/engine_1_degradation.png', dpi=300, bbox_inches='tight')

# Display the graph on your screen
plt.show()