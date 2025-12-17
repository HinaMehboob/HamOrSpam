import numpy as np
import pandas as pd

# ==========================================
# Task 1: Dataset Preparation
# ==========================================
def load_and_preprocess_data():
    print("--- Loading Data ---")
    # 1. Load Iris from CSV URL (Manual Loading as requested)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    df = pd.read_csv(url, names=cols)

    # 2. Filter for only 2 classes (Binary Classification)
    # We use 'Iris-setosa' and 'Iris-versicolor'
    df = df[df['class'].isin(['Iris-setosa', 'Iris-versicolor'])]
    
    # 3. Select features and labels
    # We use only 2 features (Sepal Length, Sepal Width) for easier plotting later
    X = df[['sepal_length', 'sepal_width']].values
    y = df['class'].values

    # 4. Convert labels to +1 and -1
    # Iris-setosa becomes -1, Iris-versicolor becomes +1
    y = np.where(y == 'Iris-setosa', -1, 1)

    # 5. Manual Train-Test Split (80/20)
    # We shuffle indices manually to avoid using sklearn.model_selection
    np.random.seed(42) # Set seed for reproducibility
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices) 
    
    split_idx = int(0.8 * len(indices))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 6. Normalize features (Standardization)
    # Formula: (x - mean) / std_dev
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, y_train, X_test, y_test

# Test the function to make sure it works
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_and_preprocess_data()
    print(f"Training Data Shape: {X_train.shape}")
    print(f"Test Data Shape: {X_test.shape}")
    print(f"First 5 Labels: {y_train[:5]}")
    print("Task 1 Complete: Data loaded and split manually.")