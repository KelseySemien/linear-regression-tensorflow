import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

print(f"Python version: {__import__('sys').version}")
print(f"TensorFlow version: {tf.__version__}")

# Sets random seeds for reproducibility
np.random.seed(101)
tf.random.set_seed(101)

# Generates random linear data
x = np.linspace(0, 50, 50)
y = np.linspace(0, 50, 50)

# Adds noise to the data
x += np.random.uniform(-4, 4, 50)
y += np.random.uniform(-4, 4, 50)

n = len(x)  # Number of data points

print("=" * 60)
print("DATA GENERATED SUCCESSFULLY!")
print("=" * 60)
print(f"Number of data points: {n}")
print(f"X range: {x.min():.2f} to {x.max():.2f}")
print(f"Y range: {y.min():.2f} to {y.max():.2f}")
print("=" * 60)

# ============================================
# STEP 1: Plot the training data
# ============================================
plt.figure(figsize=(10, 6))
plt.scatter(x, y, color='blue', label='Training Data')
plt.xlabel('X values')
plt.ylabel('Y values')
plt.title('Training Data for Linear Regression')
plt.legend()
plt.grid(True)
plt.show(block=False)
print("Plot 1: Training data displayed")

# ============================================
# STEP 2 & 3: Create model using tf.keras (TensorFlow 2.x)
# ============================================
print("\nCreating model...")
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=(1,), 
                         kernel_initializer=tf.keras.initializers.RandomUniform(minval=-1, maxval=1),
                         bias_initializer=tf.keras.initializers.RandomUniform(minval=-1, maxval=1))
])
print("Model created successfully!")

# ============================================
# STEP 4: Define hyperparameters
# ============================================
learning_rate = 0.01
training_epochs = 1000
print(f"Learning rate: {learning_rate}")
print(f"Training epochs: {training_epochs}")

# ============================================
# STEP 5: Define optimizer and loss function
# ============================================
optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
model.compile(optimizer=optimizer, loss='mse')  # 'mse' = Mean Squared Error
print("Model compiled successfully!")

# ============================================
# STEP 6: Training process
# ============================================
print("\n" + "=" * 60)
print("STARTING TRAINING...")
print("=" * 60)

history = model.fit(
    x, y,
    epochs=training_epochs,
    verbose=0,  # Silent training
    batch_size=n  # Uses all data for each epoch
)

# Prints progress every 100 epochs
print("Training progress:")
print("-" * 40)
for epoch in range(100, training_epochs + 1, 100):
    loss = history.history['loss'][epoch-1]
    print(f'Epoch {epoch:4d}: Cost = {loss:.4f}')
print("-" * 40)

# ============================================
# STEP 7: Print final results
# ============================================
weights = model.layers[0].get_weights()
final_W = weights[0][0][0]
final_b = weights[1][0]
final_cost = history.history['loss'][-1]

print("\n" + "=" * 40)
print("FINAL RESULTS:")
print("=" * 40)
print(f'Final Cost (MSE): {final_cost:.4f}')
print(f'Final Weight (W): {final_W:.4f}')
print(f'Final Bias (b): {final_b:.4f}')
print(f'Equation: y = {final_W:.4f}x + {final_b:.4f}')
print("=" * 40)

# ============================================
# STEP 8: Plot fitted line on original data
# ============================================
print("\nGenerating predictions...")
y_pred = model.predict(x, verbose=0)

# Creates the plot
plt.figure(figsize=(10, 6))

# Plots original data points
plt.scatter(x, y, color='blue', alpha=0.7, label='Training Data')

# Plots the fitted line
plt.plot(x, y_pred, color='red', linewidth=2, label='Fitted Line')

# Adds labels and title
plt.xlabel('X values')
plt.ylabel('Y values')
plt.title('Linear Regression: Fitted Line on Original Data')
plt.legend()
plt.grid(True)

# Displays the equation on the plot
equation = f'y = {final_W:.2f}x + {final_b:.2f}'
plt.text(5, 40, equation, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

plt.show()
print("Plot 2: Fitted line displayed")

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print("You should now see two plot windows.")
print("If you don't see them, they might be minimized or behind other windows.")