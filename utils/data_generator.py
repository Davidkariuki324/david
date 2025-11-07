"""
Synthetic Hyperspectral Data Generator
Generate synthetic hyperspectral data for testing and demonstration
"""

import numpy as np
from typing import Tuple, Optional


class HyperspectralDataGenerator:
    """
    Generate synthetic hyperspectral data with realistic spectral signatures
    """

    def __init__(self, seed: int = 42):
        """
        Initialize data generator

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)

    def generate_healthy_crop_signature(self, wavelengths: np.ndarray) -> np.ndarray:
        """
        Generate spectral signature for healthy vegetation

        Args:
            wavelengths: Array of wavelengths (nm)

        Returns:
            Reflectance values
        """
        signature = np.zeros_like(wavelengths, dtype=np.float32)

        # Visible region (400-700 nm): Low reflectance with green peak
        visible_mask = (wavelengths >= 400) & (wavelengths <= 700)
        signature[visible_mask] = 0.05 + 0.05 * np.random.randn(np.sum(visible_mask))

        # Green peak around 550 nm
        green_mask = (wavelengths >= 500) & (wavelengths <= 600)
        green_center = 550
        signature[green_mask] += 0.1 * np.exp(-((wavelengths[green_mask] - green_center) ** 2) / 1000)

        # Red edge (680-750 nm): Sharp increase
        red_edge_mask = (wavelengths >= 680) & (wavelengths <= 750)
        red_edge_vals = (wavelengths[red_edge_mask] - 680) / 70  # Linear increase
        signature[red_edge_mask] = 0.1 + 0.4 * red_edge_vals

        # NIR plateau (750-1300 nm): High reflectance
        nir_mask = (wavelengths >= 750) & (wavelengths <= 1300)
        signature[nir_mask] = 0.5 + 0.05 * np.random.randn(np.sum(nir_mask))

        # Water absorption bands (1400-1900 nm, 1900-2500 nm)
        water1_mask = (wavelengths >= 1400) & (wavelengths <= 1900)
        signature[water1_mask] = 0.3 + 0.05 * np.random.randn(np.sum(water1_mask))

        water2_mask = (wavelengths >= 1900) & (wavelengths <= 2500)
        signature[water2_mask] = 0.2 + 0.05 * np.random.randn(np.sum(water2_mask))

        # Ensure non-negative
        signature = np.clip(signature, 0, 1)

        return signature

    def generate_stressed_crop_signature(self, wavelengths: np.ndarray, stress_type: str = 'water') -> np.ndarray:
        """
        Generate spectral signature for stressed vegetation

        Args:
            wavelengths: Array of wavelengths (nm)
            stress_type: Type of stress ('water', 'nutrient', 'disease')

        Returns:
            Reflectance values
        """
        # Start with healthy signature
        signature = self.generate_healthy_crop_signature(wavelengths)

        if stress_type == 'water':
            # Water stress: Reduced NIR, increased SWIR
            nir_mask = (wavelengths >= 750) & (wavelengths <= 1300)
            signature[nir_mask] *= 0.7  # Reduce NIR reflectance

            swir_mask = (wavelengths >= 1500) & (wavelengths <= 1800)
            signature[swir_mask] *= 1.2  # Increase SWIR

        elif stress_type == 'nutrient':
            # Nutrient stress: Reduced chlorophyll absorption
            red_mask = (wavelengths >= 650) & (wavelengths <= 690)
            signature[red_mask] *= 1.3  # Increase red reflectance

            green_mask = (wavelengths >= 500) & (wavelengths <= 600)
            signature[green_mask] *= 0.9  # Reduce green peak

        elif stress_type == 'disease':
            # Disease: Overall reduced vigor, patchy reflectance
            signature *= 0.8
            signature += 0.1 * np.random.randn(len(wavelengths))

        # Ensure valid range
        signature = np.clip(signature, 0, 1)

        return signature

    def generate_soil_signature(self, wavelengths: np.ndarray) -> np.ndarray:
        """
        Generate spectral signature for bare soil

        Args:
            wavelengths: Array of wavelengths (nm)

        Returns:
            Reflectance values
        """
        # Soil: Gradual increase from visible to SWIR
        signature = 0.1 + 0.3 * (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())

        # Add some variation
        signature += 0.05 * np.random.randn(len(wavelengths))

        # Ensure valid range
        signature = np.clip(signature, 0, 1)

        return signature

    def generate_synthetic_field(
        self,
        height: int = 100,
        width: int = 100,
        n_bands: int = 200,
        wavelength_range: Tuple[float, float] = (400, 2500),
        anomaly_ratio: float = 0.1,
        anomaly_type: str = 'water'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic hyperspectral field data with anomalies

        Args:
            height: Image height in pixels
            width: Image width in pixels
            n_bands: Number of spectral bands
            wavelength_range: (min, max) wavelength in nm
            anomaly_ratio: Proportion of anomalous pixels
            anomaly_type: Type of anomaly ('water', 'nutrient', 'disease', 'mixed')

        Returns:
            Tuple of (data_cube, ground_truth_mask, wavelengths)
        """
        # Generate wavelengths
        wavelengths = np.linspace(wavelength_range[0], wavelength_range[1], n_bands)

        # Initialize data cube
        data_cube = np.zeros((height, width, n_bands), dtype=np.float32)

        # Generate ground truth mask (1 = anomaly, 0 = normal)
        ground_truth = np.zeros((height, width), dtype=np.int32)

        # Generate base healthy crop field
        healthy_signature = self.generate_healthy_crop_signature(wavelengths)

        for i in range(height):
            for j in range(width):
                # Add spatial variation to healthy signature
                variation = 1.0 + 0.1 * np.random.randn()
                data_cube[i, j, :] = healthy_signature * variation

        # Add anomalous regions
        n_anomalies = int(height * width * anomaly_ratio)

        if anomaly_type == 'mixed':
            stress_types = ['water', 'nutrient', 'disease']
        else:
            stress_types = [anomaly_type]

        for _ in range(n_anomalies):
            # Random location
            i = np.random.randint(0, height)
            j = np.random.randint(0, width)

            # Random stress type
            stress = np.random.choice(stress_types)

            # Generate stressed signature
            stressed_signature = self.generate_stressed_crop_signature(wavelengths, stress)

            # Add to data cube
            data_cube[i, j, :] = stressed_signature

            # Mark in ground truth
            ground_truth[i, j] = 1

        # Add some spatial clustering to anomalies (more realistic)
        anomaly_coords = np.where(ground_truth == 1)
        for idx in range(len(anomaly_coords[0])):
            i, j = anomaly_coords[0][idx], anomaly_coords[1][idx]

            # Add neighboring pixels with probability
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    if di == 0 and dj == 0:
                        continue

                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        if np.random.rand() < 0.3 and ground_truth[ni, nj] == 0:
                            stress = np.random.choice(stress_types)
                            stressed_signature = self.generate_stressed_crop_signature(wavelengths, stress)
                            data_cube[ni, nj, :] = stressed_signature
                            ground_truth[ni, nj] = 1

        # Add noise
        noise = 0.02 * np.random.randn(height, width, n_bands)
        data_cube += noise

        # Ensure valid range
        data_cube = np.clip(data_cube, 0, 1)

        return data_cube, ground_truth, wavelengths

    def generate_multi_class_field(
        self,
        height: int = 100,
        width: int = 100,
        n_bands: int = 200,
        wavelength_range: Tuple[float, float] = (400, 2500)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate field with multiple crop types and conditions

        Args:
            height: Image height in pixels
            width: Image width in pixels
            n_bands: Number of spectral bands
            wavelength_range: (min, max) wavelength in nm

        Returns:
            Tuple of (data_cube, class_map, wavelengths)
        """
        wavelengths = np.linspace(wavelength_range[0], wavelength_range[1], n_bands)
        data_cube = np.zeros((height, width, n_bands), dtype=np.float32)
        class_map = np.zeros((height, width), dtype=np.int32)

        # Define regions for different classes
        # 0: Healthy crop, 1: Water stress, 2: Nutrient stress, 3: Disease, 4: Soil

        for i in range(height):
            for j in range(width):
                # Determine class based on location (create spatial patterns)
                if i < height // 3:
                    cls = 0  # Healthy
                    sig = self.generate_healthy_crop_signature(wavelengths)
                elif i < 2 * height // 3:
                    if j < width // 2:
                        cls = 1  # Water stress
                        sig = self.generate_stressed_crop_signature(wavelengths, 'water')
                    else:
                        cls = 2  # Nutrient stress
                        sig = self.generate_stressed_crop_signature(wavelengths, 'nutrient')
                else:
                    if j < width // 3:
                        cls = 3  # Disease
                        sig = self.generate_stressed_crop_signature(wavelengths, 'disease')
                    else:
                        cls = 4  # Soil
                        sig = self.generate_soil_signature(wavelengths)

                # Add variation
                variation = 1.0 + 0.1 * np.random.randn()
                data_cube[i, j, :] = sig * variation
                class_map[i, j] = cls

        # Add noise
        noise = 0.02 * np.random.randn(height, width, n_bands)
        data_cube += noise
        data_cube = np.clip(data_cube, 0, 1)

        return data_cube, class_map, wavelengths
