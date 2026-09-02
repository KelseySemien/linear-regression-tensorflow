# Linear Regression with TensorFlow

A complete implementation of univariate linear regression using TensorFlow 2.x, demonstrating the fundamental concepts of supervised learning through gradient descent optimization.

## 📋 Project Overview

This project implements a simple linear regression model to learn the relationship between two variables (`x` and `y`) in synthetically generated data. The data includes controlled noise to simulate real-world variability, and the model learns to approximate the underlying linear trend through iterative gradient descent.

## 🎯 Key Features

- **Data generation** with 50 random points, including noise
- **Model architecture** using `tf.keras.Sequential` with a single Dense layer
- **Training loop** over 1,000 epochs with adjustable learning rate
- **Visualization** of training data and fitted regression line
- **Performance metrics** including Mean Squared Error (MSE)
- **Hyperparameter exploration** (learning rate, epochs)

## 📁 Files in This Repository

| File | Description |
|------|-------------|
| `linear_regression.py` | Main Python script with complete implementation |
| `module 3 critical thinking.pdf` | Written analysis and experimental documentation |
| `/screenshots/` | Contains all output plots and terminal screenshots |

### Screenshots

| Image | Description |
|-------|-------------|
| `Figure_1.png` | Scatter plot of the original training data with noise |
| `Figure_2.png` | Fitted regression line overlaid on the data |
| `Screenshot_2026-08-16_121713.png` | Terminal output showing the training process and results |

## 🚀 How to Run

### Prerequisites
- Python 3.x
- TensorFlow 2.x
- NumPy
- Matplotlib

### Installation
```bash
pip install tensorflow numpy matplotlib

## Run the Script
python linear_regression.py

🏗️ Model Architecture
Input layer: 1 neuron (for single feature x)

Output layer: 1 neuron (predicts y)

Activation: Linear (no activation function)

Loss function: Mean Squared Error (MSE)

Optimizer: Stochastic Gradient Descent (SGD)

Learning rate: 0.01 (configurable)

Training epochs: 1,000 (configurable)

📊 Results
The model should converge to a weight near 1.0 and bias near 0.0, reflecting the original data generation process:

text
Final Cost (MSE): ~0.4 - 1.0
Final Weight (W): ~0.95 - 1.05
Final Bias (b): ~-2.0 - 2.0
Equation: y = W*x + b
Note: Results may vary slightly due to random initialization and noise.

📝 Assignment Context
This project was completed as part of a graduate-level machine learning capstone course (CSC580) to:

Understand the mathematical foundation of linear regression

Gain practical experience with TensorFlow 2.x

Implement gradient descent optimization

Visualize model performance and interpret results

🤔 What I Learned
Data noise makes the learning process more realistic and requires careful optimization

Learning rate selection is critical—too high leads to divergence, too low slows convergence

TensorFlow's automatic differentiation simplifies the implementation of gradient descent

Visualization is essential for understanding model performance and diagnosing issues

Batch size of the entire dataset (n) works for small datasets but scales poorly

🛠️ Technologies Used
TensorFlow 2.x - Deep learning framework

NumPy - Numerical computations and data generation

Matplotlib - Data visualization

Python 3.x - Programming language

