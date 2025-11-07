# Crop Anomaly Detection using Hyperspectral Data

An advanced agricultural monitoring system powered by hyperspectral imaging for early detection of crop stress and anomalies.

## Overview

This application uses hyperspectral remote sensing data to detect anomalies in agricultural fields, enabling early identification of crop stress due to water deficiency, nutrient imbalances, diseases, and other factors. The system employs multiple machine learning algorithms and spectral analysis techniques to provide comprehensive crop health assessment.

## Features

- **Multiple Anomaly Detection Algorithms**
  - RX Detector (Reed-Xiaoli) - Classic hyperspectral anomaly detection
  - Isolation Forest - Ensemble-based anomaly detection
  - Autoencoder - Deep learning-based detection
  - Ensemble methods combining multiple algorithms

- **Vegetation Indices Calculation**
  - NDVI (Normalized Difference Vegetation Index)
  - EVI (Enhanced Vegetation Index)
  - SAVI (Soil Adjusted Vegetation Index)
  - GNDVI (Green NDVI)
  - NDRE (Normalized Difference Red Edge)
  - CRI (Carotenoid Reflectance Index)
  - ARI (Anthocyanin Reflectance Index)
  - WBI (Water Band Index)
  - PRI (Photochemical Reflectance Index)
  - MCARI (Modified Chlorophyll Absorption Ratio Index)
  - TCARI (Transformed Chlorophyll Absorption Reflectance Index)

- **Comprehensive Visualization**
  - RGB false-color composites
  - Anomaly detection heatmaps
  - Vegetation index maps
  - Spectral signature analysis
  - Statistical analysis and performance metrics

- **Synthetic Data Generation**
  - Generate realistic hyperspectral data for testing
  - Multiple stress types (water, nutrient, disease)
  - Configurable spatial and spectral parameters

## Project Structure

```
.
├── src/
│   ├── hyperspectral_processor.py  # Hyperspectral data processing
│   ├── vegetation_indices.py       # Vegetation indices calculation
│   └── anomaly_detector.py         # Anomaly detection algorithms
├── utils/
│   └── data_generator.py           # Synthetic data generation
├── data/                           # Data storage
├── models/                         # Trained model storage
├── streamlit_app.py               # Main web application
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Davidkariuki324/david.git
cd david
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Application

Start the Streamlit web application:

```bash
streamlit run streamlit_app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Using the Interface

1. **Configure Data Generation**
   - Adjust image dimensions (height, width)
   - Set number of spectral bands
   - Configure anomaly ratio and type
   - Set random seed for reproducibility

2. **Select Detection Algorithm**
   - RX Detector: Classic Mahalanobis distance-based detection
   - Isolation Forest: Ensemble method with contamination parameter
   - Ensemble: Combines multiple algorithms for robust detection

3. **Adjust Detection Parameters**
   - Set detection threshold using percentile slider
   - Higher percentile = stricter detection (fewer anomalies)

4. **Choose Visualizations**
   - RGB Composite: False-color image representation
   - Vegetation Indices: Calculate and display various indices
   - Spectral Signatures: Analyze spectral profiles of pixels
   - Statistics: View detection performance metrics

5. **Run Detection**
   - Click "Run Detection" button
   - Explore results through interactive visualizations
   - Click on pixels to view detailed spectral signatures

### Using the Python API

#### Hyperspectral Data Processing

```python
from src.hyperspectral_processor import HyperspectralProcessor
import numpy as np

# Load data
processor = HyperspectralProcessor()
data = np.load('your_hyperspectral_data.npy')
wavelengths = np.load('wavelengths.npy')

processor.load_data(data, wavelengths)

# Normalize
normalized = processor.normalize(method='minmax')

# Apply smoothing
smoothed = processor.apply_savitzky_golay(window_length=5)

# Reduce dimensionality
reduced, transformer = processor.reduce_dimensionality(method='pca', n_components=10)
```

#### Vegetation Indices

```python
from src.vegetation_indices import VegetationIndices

# Calculate indices
vi_calculator = VegetationIndices(data, wavelengths)
ndvi = vi_calculator.calculate_ndvi()
evi = vi_calculator.calculate_evi()

# Calculate all indices
all_indices = vi_calculator.calculate_all_indices()
```

#### Anomaly Detection

```python
from src.anomaly_detector import RXDetector, IsolationForestDetector, EnsembleAnomalyDetector

# Reshape data to 2D (pixels x bands)
data_2d = data.reshape(-1, data.shape[2])

# RX Detector
rx = RXDetector()
rx_scores = rx.fit_predict(data_2d)

# Isolation Forest
iso = IsolationForestDetector(contamination=0.1)
iso_scores = iso.fit_predict(data_2d)

# Ensemble
ensemble = EnsembleAnomalyDetector(methods=['rx', 'isolation_forest'])
results = ensemble.fit_predict(data_2d)
ensemble_scores = results['ensemble']

# Reshape back to 2D map
anomaly_map = ensemble_scores.reshape(data.shape[0], data.shape[1])
```

#### Synthetic Data Generation

```python
from utils.data_generator import HyperspectralDataGenerator

generator = HyperspectralDataGenerator(seed=42)

# Generate field with anomalies
data, ground_truth, wavelengths = generator.generate_synthetic_field(
    height=100,
    width=100,
    n_bands=200,
    wavelength_range=(400, 2500),
    anomaly_ratio=0.1,
    anomaly_type='water'
)
```

## Technical Details

### Anomaly Detection Algorithms

#### RX Detector (Reed-Xiaoli)

The RX detector is a classical hyperspectral anomaly detection algorithm based on the Mahalanobis distance. It assumes that background pixels follow a multivariate normal distribution and detects anomalies as pixels with unusual spectral signatures.

**Formula:**
```
D(x) = (x - μ)ᵀ Σ⁻¹ (x - μ)
```

Where:
- x is the pixel spectrum
- μ is the mean spectrum
- Σ is the covariance matrix

#### Isolation Forest

Isolation Forest is an ensemble method that isolates anomalies by randomly selecting features and split values. Anomalies are easier to isolate and require fewer splits in the tree structure.

**Key Parameters:**
- `n_estimators`: Number of trees in the forest
- `contamination`: Expected proportion of anomalies

#### Autoencoder

Deep learning approach that learns to reconstruct normal patterns. Anomalies produce high reconstruction errors.

**Architecture:**
- Encoder: Compress spectral data to lower dimension
- Decoder: Reconstruct original spectrum
- Anomaly Score: Reconstruction error (MSE)

### Vegetation Indices

Vegetation indices are mathematical combinations of spectral bands that highlight specific plant characteristics:

- **NDVI**: Overall vegetation vigor and biomass
- **EVI**: Enhanced sensitivity in high biomass regions
- **SAVI**: Reduces soil brightness influence
- **NDRE**: Chlorophyll content and nitrogen status
- **WBI**: Water content and stress
- **PRI**: Photosynthetic activity

## Performance Metrics

The system calculates standard classification metrics:

- **Accuracy**: Overall correctness of predictions
- **Precision**: Proportion of correct anomaly detections
- **Recall**: Proportion of actual anomalies detected
- **F1 Score**: Harmonic mean of precision and recall

## Use Cases

1. **Precision Agriculture**
   - Early detection of crop stress
   - Targeted intervention planning
   - Yield optimization

2. **Irrigation Management**
   - Identify water-stressed areas
   - Optimize irrigation schedules
   - Water conservation

3. **Nutrient Management**
   - Detect nutrient deficiencies
   - Variable rate fertilizer application
   - Soil health monitoring

4. **Disease Detection**
   - Early identification of plant diseases
   - Prevent disease spread
   - Reduce pesticide use

5. **Research and Development**
   - Agricultural research
   - Algorithm development
   - Sensor calibration

## Data Requirements

### Input Data Format

Hyperspectral data should be provided as:
- **Format**: 3D NumPy array (height × width × bands)
- **Data Type**: float32 or float64
- **Value Range**: Reflectance values [0, 1] or [0, 100]
- **Wavelengths**: 1D array of wavelength values (nm)

### Recommended Specifications

- **Spatial Resolution**: 0.5-10 meters per pixel
- **Spectral Range**: 400-2500 nm (visible to SWIR)
- **Spectral Resolution**: 5-10 nm bandwidth
- **Number of Bands**: 100-300 bands
- **Signal-to-Noise Ratio**: >100:1

## Limitations and Considerations

1. **Computational Requirements**
   - Large hyperspectral datasets require significant memory
   - Processing time increases with image size
   - GPU acceleration recommended for deep learning methods

2. **Environmental Factors**
   - Atmospheric correction may be required
   - Sun angle and illumination conditions affect reflectance
   - Cloud shadows can be misidentified as anomalies

3. **Ground Truth**
   - Validation requires field measurements
   - Anomaly labels may be subjective
   - Temporal dynamics of crop stress

4. **Sensor Characteristics**
   - Different sensors have different spectral bands
   - Calibration and preprocessing required
   - Noise characteristics vary by sensor

## Future Enhancements

- [ ] Support for real hyperspectral data formats (ENVI, HDF5)
- [ ] Atmospheric correction preprocessing
- [ ] Time-series analysis for temporal monitoring
- [ ] Deep learning models (CNN, Transformer)
- [ ] Export functionality for results
- [ ] API for batch processing
- [ ] Mobile application integration
- [ ] Real-time monitoring dashboard

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## References

1. Reed, I. S., & Yu, X. (1990). Adaptive multiple-band CFAR detection of an optical pattern with unknown spectral distribution. IEEE Transactions on Acoustics, Speech, and Signal Processing.

2. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation forest. IEEE International Conference on Data Mining.

3. Rouse, J. W., et al. (1974). Monitoring vegetation systems in the Great Plains with ERTS.

4. Huete, A. R., et al. (2002). Overview of the radiometric and biophysical performance of the MODIS vegetation indices.

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.

## Acknowledgments

- Built with Streamlit
- Powered by scikit-learn and TensorFlow
- Spectral analysis tools inspired by remote sensing research community
