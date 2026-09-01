import numpy as np

class OrdinaryLeastSquares:
    def __init__(self):
        self.weights = None

    def _add_intercept(self, X):
        """Adds a column of ones to the input matrix X to account for the intercept."""
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)

    def fit(self, X, y):
        """
        Fits the OLS model using the closed-form normal equations.
        """
        X_b = self._add_intercept(X)
        
        # Normal equations: (X^T X) w = X^T y
        A = X_b.T @ X_b
        b = X_b.T @ y
        
        # using np.linalg.solve instead of inv() because it's numerically safer
        # keeping the inv() line commented out just in case
        ##self.weights = np.linalg.inv(A) @ b
        self.weights = np.linalg.solve(A, b)

    def predict(self, X):
        """Predicts the target values for the given input matrix X."""
        X_b = self._add_intercept(X)
        return X_b @ self.weights


class RidgeRegression:
    def __init__(self, lambda_reg=1.0):
        self.lambda_reg = lambda_reg
        self.weights = None

    def _add_intercept(self, X):
        """Adds a column of ones to the input matrix X to account for the intercept (bias)."""
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)

    def fit(self, X, y):
        """
        Fits the Ridge model using the closed-form regularized normal equations.
        """
        X_b = self._add_intercept(X)
        n_features = X_b.shape[1]
        
        A = X_b.T @ X_b
        
        # Create an identity matrix for the regularization term
        I = np.eye(n_features)
        
        # preventing regularization of the intercept term. Do not penalize the intercept! 
        # zeroing out the first element leaves the bias untouched.
        I[0, 0] = 0 
        
        # We need to solve: (X^T * X + lambda * I) * w = X^T * y
        A_reg = A + (self.lambda_reg * I)
        b = X_b.T @ y
        
        ##self.weights = np.linalg.inv(A_reg) @ b
        self.weights = np.linalg.solve(A_reg, b)

    def predict(self, X):
        """Predicts the target values for the given input matrix X."""
        X_b = self._add_intercept(X)
        return X_b @ self.weights