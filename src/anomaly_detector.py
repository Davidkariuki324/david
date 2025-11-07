"""
Anomaly Detection Module
Implements various anomaly detection algorithms for hyperspectral crop analysis
"""

import numpy as np
from typing import Tuple, Optional, Dict
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EmpiricalCovariance
import warnings
warnings.filterwarnings('ignore')


class RXDetector:
    """
    Reed-Xiaoli (RX) Anomaly Detector
    Classic hyperspectral anomaly detection algorithm based on Mahalanobis distance
    """

    def __init__(self):
        self.mean = None
        self.cov_inv = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        """
        Fit the RX detector on background data

        Args:
            X: 2D array (n_samples, n_features)
        """
        # Calculate mean vector
        self.mean = np.mean(X, axis=0)

        # Calculate covariance matrix
        cov = np.cov(X, rowvar=False)

        # Add regularization to ensure invertibility
        n_features = cov.shape[0]
        cov += np.eye(n_features) * 1e-6

        # Compute inverse covariance
        try:
            self.cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # Use pseudo-inverse if regular inverse fails
            self.cov_inv = np.linalg.pinv(cov)

        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores using Mahalanobis distance

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before prediction")

        # Center the data
        X_centered = X - self.mean

        # Compute Mahalanobis distance
        scores = np.sum(X_centered @ self.cov_inv * X_centered, axis=1)

        return scores

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and predict in one step

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores
        """
        self.fit(X)
        return self.predict(X)


class IsolationForestDetector:
    """
    Isolation Forest Anomaly Detector
    Ensemble method for anomaly detection
    """

    def __init__(self, n_estimators: int = 100, contamination: float = 0.1, random_state: int = 42):
        """
        Initialize Isolation Forest detector

        Args:
            n_estimators: Number of trees
            contamination: Expected proportion of outliers
            random_state: Random seed
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state
        )
        self.fitted = False

    def fit(self, X: np.ndarray):
        """
        Fit the Isolation Forest model

        Args:
            X: 2D array (n_samples, n_features)
        """
        self.model.fit(X)
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores (negative values indicate anomalies)
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before prediction")

        # decision_function returns anomaly scores
        scores = -self.model.decision_function(X)  # Negate so higher = more anomalous
        return scores

    def predict_labels(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary labels (1 for anomaly, -1 for normal)

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Binary labels
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before prediction")

        return self.model.predict(X)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and predict in one step

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores
        """
        self.fit(X)
        return self.predict(X)


class AutoencoderDetector:
    """
    Autoencoder-based Anomaly Detector
    Uses reconstruction error as anomaly score
    """

    def __init__(self, encoding_dim: int = 32, epochs: int = 50, batch_size: int = 32):
        """
        Initialize Autoencoder detector

        Args:
            encoding_dim: Dimension of encoded representation
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        self.encoding_dim = encoding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.fitted = False
        self.threshold = None

    def _build_model(self, input_dim: int):
        """
        Build autoencoder model using Keras

        Args:
            input_dim: Input dimension
        """
        try:
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            raise ImportError("TensorFlow/Keras required for Autoencoder detector")

        # Encoder
        encoder_input = keras.Input(shape=(input_dim,))
        encoded = layers.Dense(128, activation='relu')(encoder_input)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)

        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)

        # Autoencoder model
        self.model = keras.Model(encoder_input, decoded)
        self.model.compile(optimizer='adam', loss='mse')

    def fit(self, X: np.ndarray, validation_split: float = 0.1):
        """
        Train the autoencoder

        Args:
            X: 2D array (n_samples, n_features)
            validation_split: Fraction of data to use for validation
        """
        input_dim = X.shape[1]
        self._build_model(input_dim)

        # Train the model
        self.model.fit(
            X, X,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            verbose=0
        )

        # Calculate reconstruction errors on training data to set threshold
        reconstructions = self.model.predict(X, verbose=0)
        reconstruction_errors = np.mean(np.square(X - reconstructions), axis=1)
        self.threshold = np.percentile(reconstruction_errors, 95)

        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores based on reconstruction error

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores (reconstruction errors)
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before prediction")

        reconstructions = self.model.predict(X, verbose=0)
        reconstruction_errors = np.mean(np.square(X - reconstructions), axis=1)

        return reconstruction_errors

    def predict_labels(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary labels based on threshold

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Binary labels (1 for anomaly, 0 for normal)
        """
        scores = self.predict(X)
        return (scores > self.threshold).astype(int)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and predict in one step

        Args:
            X: 2D array (n_samples, n_features)

        Returns:
            Anomaly scores
        """
        self.fit(X)
        return self.predict(X)


class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining multiple algorithms
    """

    def __init__(self, methods: list = None):
        """
        Initialize ensemble detector

        Args:
            methods: List of detector names to use ['rx', 'isolation_forest', 'autoencoder']
        """
        if methods is None:
            methods = ['rx', 'isolation_forest']

        self.methods = methods
        self.detectors = {}
        self.fitted = False

    def fit(self, X: np.ndarray):
        """
        Fit all detectors

        Args:
            X: 2D array (n_samples, n_features)
        """
        if 'rx' in self.methods:
            self.detectors['rx'] = RXDetector()
            self.detectors['rx'].fit(X)

        if 'isolation_forest' in self.methods:
            self.detectors['isolation_forest'] = IsolationForestDetector()
            self.detectors['isolation_forest'].fit(X)

        if 'autoencoder' in self.methods:
            self.detectors['autoencoder'] = AutoencoderDetector()
            self.detectors['autoencoder'].fit(X)

        self.fitted = True

    def predict(self, X: np.ndarray, aggregation: str = 'mean') -> Dict[str, np.ndarray]:
        """
        Predict using all detectors and aggregate

        Args:
            X: 2D array (n_samples, n_features)
            aggregation: How to aggregate scores ('mean', 'max', 'vote')

        Returns:
            Dictionary with individual and aggregated scores
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before prediction")

        scores = {}

        # Get scores from each detector
        for name, detector in self.detectors.items():
            scores[name] = detector.predict(X)

        # Normalize scores to [0, 1] range
        normalized_scores = {}
        for name, score in scores.items():
            min_val = np.min(score)
            max_val = np.max(score)
            if max_val - min_val > 0:
                normalized_scores[name] = (score - min_val) / (max_val - min_val)
            else:
                normalized_scores[name] = score

        # Aggregate scores
        score_matrix = np.stack(list(normalized_scores.values()), axis=1)

        if aggregation == 'mean':
            aggregated = np.mean(score_matrix, axis=1)
        elif aggregation == 'max':
            aggregated = np.max(score_matrix, axis=1)
        elif aggregation == 'vote':
            # Vote based on whether each method's score is above median
            votes = score_matrix > np.median(score_matrix, axis=0)
            aggregated = np.sum(votes, axis=1) / len(self.methods)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")

        result = {**normalized_scores, 'ensemble': aggregated}
        return result

    def fit_predict(self, X: np.ndarray, aggregation: str = 'mean') -> Dict[str, np.ndarray]:
        """
        Fit and predict in one step

        Args:
            X: 2D array (n_samples, n_features)
            aggregation: How to aggregate scores

        Returns:
            Dictionary with individual and aggregated scores
        """
        self.fit(X)
        return self.predict(X, aggregation)
