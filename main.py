import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from models.regression import OrdinaryLeastSquares, RidgeRegression

#Synthetic Data Generation
def generate_synthetic_data(n_samples=300, n_features=15, noise=1.0, seed= 42):
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features) * 1
    y = X @ true_weights + np.random.randn(n_samples) * noise
    return X, y

#Error Calculation Mean Squared Error (MSE)
def calculate_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

#Train-Test Split
def custom_train_test_split(X, y, test_size=0.2, random_state=42):
    if random_state is not None:
        np.random.seed(random_state)
        
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    
    split_idx = int(X.shape[0] * (1 - test_size))
    
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


# Main loop to test how lambda affects error and stability
def run_stability_experiment(X_train, y_train, X_test, y_test, lambdas):
    results = {'train_error': [], 'test_error': [], 'stability': []}
    
    for lam in lambdas:
        model = RidgeRegression(lambda_reg=lam)
        model.fit(X_train, y_train)
        base_preds = model.predict(X_test)
        
        results['train_error'].append(calculate_mse(y_train, model.predict(X_train)))
        results['test_error'].append(calculate_mse(y_test, base_preds))
        
        max_deviations = []
        n_train = X_train.shape[0]
        # Leave-one-out loop to calculate prediction deviation
        for i in range(n_train):
            # Create the subset containing n-1 samples
            X_minus_i = np.delete(X_train, i, axis=0)
            y_minus_i  = np.delete(y_train, i, axis=0)
            
            loo_model = RidgeRegression(lambda_reg=lam)
            loo_model.fit(X_minus_i, y_minus_i ) # Train on the n-1 subset
            loo_preds = loo_model.predict(X_test)
            
            max_deviations.append(np.max(np.abs(base_preds - loo_preds)))
            
        results['stability'].append(np.mean(max_deviations))
        
    return results


# Helper to plot train/test error vs stability curves
def plot_results(lambdas, results, dataset_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(lambdas, results['train_error'], label='Train Error', marker='o')
    ax1.plot(lambdas, results['test_error'], label='Test Error', marker='x')
    ax1.set_xscale('log')
    ax1.set_xlabel('Regularization Strength (lambda)')
    ax1.set_ylabel('Mean Squared Error (MSE)')
    ax1.set_title(f'{dataset_name}: Error vs. Lambda')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(lambdas, results['stability'], color='red', marker='s')
    ax2.set_xscale('log')
    ax2.set_xlabel('Regularization Strength (lambda)')
    ax2.set_ylabel('Prediction Deviation (Stability)')
    ax2.set_title(f'{dataset_name}: Stability vs. Lambda')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

# Helper for extension plots where lambda is locked and n or p changes
def calculate_single_stability(X_train, y_train, X_test, lam):
    """
    Calculates the uniform stability (Prediction Deviation) for a single fixed lambda.
    Unlike the main experiment which sweeps across multiple lambdas, this function focuses on a single lambda value to assess stability.
    """
    base_model = RidgeRegression(lambda_reg=lam)
    base_model.fit(X_train, y_train)
    base_preds = base_model.predict(X_test)
    
    max_deviations = []
    n_train = X_train.shape[0]
    
    for i in range(n_train):
       # Create the subset containing n-1 samples
        X_minus_i = np.delete(X_train, i, axis=0)
        y_minus_i = np.delete(y_train, i, axis=0)
            
        loo_model = RidgeRegression(lambda_reg=lam)
        loo_model.fit(X_minus_i, y_minus_i) # Train on the n-1 subset
        loo_preds = loo_model.predict(X_test)
        
        max_deviations.append(np.max(np.abs(base_preds - loo_preds)))
        
    return np.mean(max_deviations)

# Running extensions for sample size and dimensionality
def run_extension_experiments():
    fixed_lam = 1.0  # fix lambda to see structural impacts
    
    # 1. Dataset Size Experiment (Fixed p = 20)
    sample_sizes = [40, 80, 150, 300, 600]
    size_stability = []
    
    for n in sample_sizes:
        X, y = generate_synthetic_data(n_samples=n, n_features=20, noise=1.0)
        Xt, Xte, yt, yte = custom_train_test_split(X, y, test_size=0.2)
        stab = calculate_single_stability(Xt, yt, Xte, fixed_lam)
        size_stability.append(stab)
        
    # 2. Dimensionality Experiment (Fixed n = 100)
    dimensions = [10, 30, 60, 90, 110]
    dim_stability = []
    
    for p in dimensions:
        X, y = generate_synthetic_data(n_samples=100, n_features=p, noise=1.0)
        Xt, Xte, yt, yte = custom_train_test_split(X, y, test_size=0.2)
        stab = calculate_single_stability(Xt, yt, Xte, fixed_lam)
        dim_stability.append(stab)
        
    # Plotting extensions side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(sample_sizes, size_stability, color='blue', marker='o')
    ax1.set_xlabel('Sample Size (n)')
    ax1.set_ylabel('Prediction Deviation (Stability)')
    ax1.set_title('Stability vs. Dataset Size (Fixed p=20)')
    ax1.grid(True)
    
    ax2.plot(dimensions, dim_stability, color='green', marker='s')
    ax2.set_xlabel('Dimensionality (p)')
    ax2.set_ylabel('Prediction Deviation (Stability)')
    ax2.set_title('Stability vs. Dimensionality (Fixed n=100)')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    lambdas = np.logspace(-3, 3, 20)
    
    # Synthetic Evaluation
    X_syn, y_syn = generate_synthetic_data(n_samples=50, n_features=40, noise=1.0)
    Xs_train, Xs_test, ys_train, ys_test = custom_train_test_split(X_syn, y_syn)
    syn_results = run_stability_experiment(Xs_train, ys_train, Xs_test, ys_test, lambdas)
    plot_results(lambdas, syn_results, "Synthetic Data")
    
    # Real-world Evaluation
    X_real, y_real = load_diabetes(return_X_y=True)
    Xr_train, Xr_test, yr_train, yr_test = custom_train_test_split(X_real, y_real)
    real_results = run_stability_experiment(Xr_train, yr_train, Xr_test, yr_test, lambdas)
    plot_results(lambdas, real_results, "Diabetes Data")

    # Extension experiments
    run_extension_experiments()