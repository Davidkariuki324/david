"""
Hyperspectral Data Processing Module
Handles loading, preprocessing, and manipulation of hyperspectral imagery
"""

import numpy as np
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class HyperspectralProcessor:
    """
    Process hyperspectral data for crop anomaly detection
    """

    def __init__(self, wavelengths: Optional[np.ndarray] = None):
        """
        Initialize hyperspectral processor

        Args:
            wavelengths: Array of wavelength values (nm) for each band
        """
        self.wavelengths = wavelengths
        self.data = None
        self.shape = None

    def load_data(self, data: np.ndarray, wavelengths: Optional[np.ndarray] = None):
        """
        Load hyperspectral data cube

        Args:
            data: 3D numpy array (height, width, bands)
            wavelengths: Optional wavelength values for each band
        """
        if len(data.shape) != 3:
            raise ValueError("Data must be 3D array (height, width, bands)")

        self.data = data.astype(np.float32)
        self.shape = data.shape

        if wavelengths is not None:
            if len(wavelengths) != data.shape[2]:
                raise ValueError("Wavelength array length must match number of bands")
            self.wavelengths = wavelengths
        elif self.wavelengths is None:
            # Default wavelengths (400-2500 nm range)
            self.wavelengths = np.linspace(400, 2500, data.shape[2])

    def normalize(self, method: str = 'minmax') -> np.ndarray:
        """
        Normalize hyperspectral data

        Args:
            method: Normalization method ('minmax', 'zscore', 'l2')

        Returns:
            Normalized data
        """
        if self.data is None:
            raise ValueError("No data loaded")

        if method == 'minmax':
            min_val = np.min(self.data, axis=(0, 1), keepdims=True)
            max_val = np.max(self.data, axis=(0, 1), keepdims=True)
            normalized = (self.data - min_val) / (max_val - min_val + 1e-8)

        elif method == 'zscore':
            mean = np.mean(self.data, axis=(0, 1), keepdims=True)
            std = np.std(self.data, axis=(0, 1), keepdims=True)
            normalized = (self.data - mean) / (std + 1e-8)

        elif method == 'l2':
            norm = np.linalg.norm(self.data, axis=2, keepdims=True)
            normalized = self.data / (norm + 1e-8)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        return normalized

    def remove_noisy_bands(self, bands_to_remove: List[int]) -> np.ndarray:
        """
        Remove noisy or water absorption bands

        Args:
            bands_to_remove: List of band indices to remove

        Returns:
            Data with bands removed
        """
        if self.data is None:
            raise ValueError("No data loaded")

        mask = np.ones(self.shape[2], dtype=bool)
        mask[bands_to_remove] = False

        cleaned_data = self.data[:, :, mask]
        if self.wavelengths is not None:
            self.wavelengths = self.wavelengths[mask]

        return cleaned_data

    def apply_savitzky_golay(self, window_length: int = 5, polyorder: int = 2) -> np.ndarray:
        """
        Apply Savitzky-Golay filter for smoothing spectral signatures

        Args:
            window_length: Length of filter window (must be odd)
            polyorder: Polynomial order

        Returns:
            Smoothed data
        """
        from scipy.signal import savgol_filter

        if self.data is None:
            raise ValueError("No data loaded")

        h, w, b = self.shape
        reshaped = self.data.reshape(-1, b)
        smoothed = savgol_filter(reshaped, window_length, polyorder, axis=1)

        return smoothed.reshape(h, w, b)

    def reduce_dimensionality(self, method: str = 'pca', n_components: int = 10) -> Tuple[np.ndarray, object]:
        """
        Reduce dimensionality of hyperspectral data

        Args:
            method: Reduction method ('pca', 'ica', 'nmf')
            n_components: Number of components to keep

        Returns:
            Tuple of (reduced_data, transformer)
        """
        if self.data is None:
            raise ValueError("No data loaded")

        h, w, b = self.shape
        reshaped = self.data.reshape(-1, b)

        if method == 'pca':
            from sklearn.decomposition import PCA
            transformer = PCA(n_components=n_components)

        elif method == 'ica':
            from sklearn.decomposition import FastICA
            transformer = FastICA(n_components=n_components, random_state=42)

        elif method == 'nmf':
            from sklearn.decomposition import NMF
            # Ensure data is non-negative for NMF
            data_min = reshaped.min()
            if data_min < 0:
                reshaped = reshaped - data_min
            transformer = NMF(n_components=n_components, random_state=42)

        else:
            raise ValueError(f"Unknown reduction method: {method}")

        reduced = transformer.fit_transform(reshaped)
        reduced_cube = reduced.reshape(h, w, n_components)

        return reduced_cube, transformer

    def get_spectral_signature(self, row: int, col: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract spectral signature for a specific pixel

        Args:
            row: Row index
            col: Column index

        Returns:
            Tuple of (wavelengths, reflectance_values)
        """
        if self.data is None:
            raise ValueError("No data loaded")

        if row >= self.shape[0] or col >= self.shape[1]:
            raise ValueError("Pixel coordinates out of bounds")

        signature = self.data[row, col, :]
        return self.wavelengths, signature

    def reshape_for_analysis(self) -> np.ndarray:
        """
        Reshape data from 3D cube to 2D matrix (pixels x bands)

        Returns:
            Reshaped 2D array
        """
        if self.data is None:
            raise ValueError("No data loaded")

        h, w, b = self.shape
        return self.data.reshape(-1, b)

    def reshape_to_cube(self, data_2d: np.ndarray) -> np.ndarray:
        """
        Reshape 2D data back to 3D cube

        Args:
            data_2d: 2D array (pixels x features)

        Returns:
            3D cube (height, width, features)
        """
        if self.shape is None:
            raise ValueError("Original shape unknown")

        h, w = self.shape[0], self.shape[1]
        n_features = data_2d.shape[1]

        return data_2d.reshape(h, w, n_features)
