"""
Crop Anomaly Detection using Hyperspectral Data
Interactive web application for detecting crop anomalies
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent / 'src'))
sys.path.append(str(Path(__file__).parent / 'utils'))

from hyperspectral_processor import HyperspectralProcessor
from vegetation_indices import VegetationIndices
from anomaly_detector import RXDetector, IsolationForestDetector, EnsembleAnomalyDetector
from data_generator import HyperspectralDataGenerator

# Set page configuration
st.set_page_config(
    page_title="Crop Anomaly Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)


def plot_rgb_composite(data: np.ndarray, wavelengths: np.ndarray, title: str = "RGB Composite"):
    """Create false-color RGB composite"""
    # Find bands closest to red (670nm), green (550nm), blue (470nm)
    red_idx = np.argmin(np.abs(wavelengths - 670))
    green_idx = np.argmin(np.abs(wavelengths - 550))
    blue_idx = np.argmin(np.abs(wavelengths - 470))

    rgb = np.stack([
        data[:, :, red_idx],
        data[:, :, green_idx],
        data[:, :, blue_idx]
    ], axis=2)

    # Normalize to 0-1
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    return fig


def plot_anomaly_map(anomaly_scores: np.ndarray, title: str = "Anomaly Map"):
    """Plot anomaly detection results"""
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(anomaly_scores, cmap='hot', interpolation='nearest')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Anomaly Score', fraction=0.046, pad=0.04)
    return fig


def plot_vegetation_index(index_data: np.ndarray, title: str, cmap: str = 'RdYlGn'):
    """Plot vegetation index"""
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(index_data, cmap=cmap, interpolation='nearest')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Index Value', fraction=0.046, pad=0.04)
    return fig


def plot_spectral_signature(wavelengths: np.ndarray, signatures: dict, title: str = "Spectral Signatures"):
    """Plot spectral signatures"""
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, signature in signatures.items():
        ax.plot(wavelengths, signature, label=label, linewidth=2)

    ax.set_xlabel('Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Reflectance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    return fig


def plot_statistics(data_2d: np.ndarray, anomaly_scores: np.ndarray, threshold: float):
    """Plot detection statistics"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram of anomaly scores
    axes[0].hist(anomaly_scores, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.3f}')
    axes[0].set_xlabel('Anomaly Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Anomaly Score Distribution', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Detection summary
    n_anomalies = np.sum(anomaly_scores > threshold)
    n_normal = len(anomaly_scores) - n_anomalies

    labels = ['Normal', 'Anomaly']
    sizes = [n_normal, n_anomalies]
    colors = ['#90EE90', '#FF6B6B']

    axes[1].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Detection Summary', fontsize=12, fontweight='bold')

    plt.tight_layout()
    return fig


@st.cache_data
def generate_sample_data(height, width, n_bands, anomaly_ratio, anomaly_type, seed):
    """Generate sample hyperspectral data (cached)"""
    generator = HyperspectralDataGenerator(seed=seed)
    data, ground_truth, wavelengths = generator.generate_synthetic_field(
        height=height,
        width=width,
        n_bands=n_bands,
        wavelength_range=(400, 2500),
        anomaly_ratio=anomaly_ratio,
        anomaly_type=anomaly_type
    )
    return data, ground_truth, wavelengths


def main():
    st.title("🌾 Crop Anomaly Detection using Hyperspectral Data")
    st.markdown("### Advanced agricultural monitoring system powered by hyperspectral imaging")

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Data source
        data_source = st.radio(
            "Data Source",
            ["Generate Synthetic Data", "Upload Data (Coming Soon)"],
            index=0
        )

        if data_source == "Generate Synthetic Data":
            st.subheader("Data Generation Parameters")

            col1, col2 = st.columns(2)
            with col1:
                height = st.slider("Height (pixels)", 50, 200, 100)
                n_bands = st.slider("Number of Bands", 50, 300, 150)

            with col2:
                width = st.slider("Width (pixels)", 50, 200, 100)
                anomaly_ratio = st.slider("Anomaly Ratio", 0.05, 0.3, 0.1, 0.05)

            anomaly_type = st.selectbox(
                "Anomaly Type",
                ["water", "nutrient", "disease", "mixed"]
            )

            seed = st.number_input("Random Seed", value=42, min_value=0)

        st.divider()

        # Detection parameters
        st.subheader("Detection Parameters")

        detection_method = st.selectbox(
            "Detection Algorithm",
            ["RX Detector", "Isolation Forest", "Ensemble (RX + IF)"]
        )

        if detection_method == "Isolation Forest":
            contamination = st.slider("Contamination", 0.05, 0.3, 0.1, 0.05)

        threshold_percentile = st.slider(
            "Detection Threshold (percentile)",
            75, 99, 90
        )

        st.divider()

        # Visualization options
        st.subheader("Visualization Options")
        show_rgb = st.checkbox("RGB Composite", value=True)
        show_indices = st.checkbox("Vegetation Indices", value=True)
        show_spectral = st.checkbox("Spectral Signatures", value=True)
        show_stats = st.checkbox("Statistics", value=True)

    # Main content area
    if st.sidebar.button("🚀 Run Detection", type="primary", use_container_width=True):
        with st.spinner("Generating data and running detection..."):
            # Generate data
            data, ground_truth, wavelengths = generate_sample_data(
                height, width, n_bands, anomaly_ratio, anomaly_type, seed
            )

            # Store in session state
            st.session_state.data = data
            st.session_state.ground_truth = ground_truth
            st.session_state.wavelengths = wavelengths

            # Process data
            processor = HyperspectralProcessor(wavelengths)
            processor.load_data(data, wavelengths)

            # Normalize
            normalized_data = processor.normalize(method='minmax')

            # Reshape for detection
            data_2d = processor.reshape_for_analysis()

            # Run anomaly detection
            if detection_method == "RX Detector":
                detector = RXDetector()
                anomaly_scores = detector.fit_predict(data_2d)

            elif detection_method == "Isolation Forest":
                detector = IsolationForestDetector(contamination=contamination)
                anomaly_scores = detector.fit_predict(data_2d)

            else:  # Ensemble
                detector = EnsembleAnomalyDetector(methods=['rx', 'isolation_forest'])
                results = detector.fit_predict(data_2d)
                anomaly_scores = results['ensemble']

            # Reshape to 2D map
            anomaly_map = anomaly_scores.reshape(height, width)

            # Calculate threshold
            threshold = np.percentile(anomaly_scores, threshold_percentile)

            # Store results
            st.session_state.anomaly_map = anomaly_map
            st.session_state.anomaly_scores = anomaly_scores
            st.session_state.threshold = threshold
            st.session_state.detection_method = detection_method

            # Calculate vegetation indices
            vi_calculator = VegetationIndices(normalized_data, wavelengths)
            indices = vi_calculator.calculate_all_indices()
            st.session_state.indices = indices

        st.success("✅ Detection completed successfully!")

    # Display results if available
    if 'data' in st.session_state:
        data = st.session_state.data
        ground_truth = st.session_state.ground_truth
        wavelengths = st.session_state.wavelengths
        anomaly_map = st.session_state.anomaly_map
        threshold = st.session_state.threshold

        # Overview metrics
        st.header("📊 Detection Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Image Size", f"{data.shape[0]}×{data.shape[1]}")

        with col2:
            st.metric("Spectral Bands", data.shape[2])

        with col3:
            detected = np.sum(anomaly_map > threshold)
            st.metric("Anomalies Detected", detected)

        with col4:
            actual = np.sum(ground_truth)
            st.metric("Actual Anomalies", actual)

        # Main visualizations
        st.divider()

        # Row 1: RGB and Anomaly Map
        col1, col2, col3 = st.columns(3)

        with col1:
            if show_rgb:
                st.subheader("RGB Composite")
                fig = plot_rgb_composite(data, wavelengths)
                st.pyplot(fig)
                plt.close()

        with col2:
            st.subheader("Anomaly Detection Map")
            fig = plot_anomaly_map(anomaly_map, f"Anomaly Map ({st.session_state.detection_method})")
            st.pyplot(fig)
            plt.close()

        with col3:
            st.subheader("Ground Truth")
            fig = plot_anomaly_map(ground_truth, "Ground Truth")
            st.pyplot(fig)
            plt.close()

        # Row 2: Vegetation Indices
        if show_indices and 'indices' in st.session_state:
            st.divider()
            st.header("🌱 Vegetation Indices")

            indices = st.session_state.indices
            selected_indices = st.multiselect(
                "Select indices to display",
                list(indices.keys()),
                default=list(indices.keys())[:3]
            )

            cols = st.columns(3)
            for idx, index_name in enumerate(selected_indices):
                with cols[idx % 3]:
                    fig = plot_vegetation_index(indices[index_name], index_name)
                    st.pyplot(fig)
                    plt.close()

        # Row 3: Spectral Signatures
        if show_spectral:
            st.divider()
            st.header("📈 Spectral Analysis")

            col1, col2 = st.columns([2, 1])

            with col2:
                st.subheader("Select Pixels")
                st.write("Click on coordinates to view spectral signatures:")

                # Manual coordinate input
                row = st.number_input("Row", 0, data.shape[0]-1, data.shape[0]//2)
                col = st.number_input("Column", 0, data.shape[1]-1, data.shape[1]//2)

                # Show pixel information
                is_anomaly = anomaly_map[row, col] > threshold
                is_ground_truth = ground_truth[row, col] == 1

                st.write(f"**Anomaly Score:** {anomaly_map[row, col]:.3f}")
                st.write(f"**Detected as:** {'🔴 Anomaly' if is_anomaly else '🟢 Normal'}")
                st.write(f"**Ground Truth:** {'🔴 Anomaly' if is_ground_truth else '🟢 Normal'}")

            with col1:
                # Plot spectral signature for selected pixel
                signature = data[row, col, :]

                signatures = {
                    f"Pixel ({row}, {col})": signature
                }

                fig = plot_spectral_signature(wavelengths, signatures)
                st.pyplot(fig)
                plt.close()

        # Statistics
        if show_stats:
            st.divider()
            st.header("📉 Detection Statistics")

            fig = plot_statistics(st.session_state.data.reshape(-1, data.shape[2]),
                                st.session_state.anomaly_scores,
                                threshold)
            st.pyplot(fig)
            plt.close()

            # Performance metrics (if ground truth available)
            st.subheader("Performance Metrics")

            predicted = (anomaly_map > threshold).astype(int)

            true_positive = np.sum((predicted == 1) & (ground_truth == 1))
            false_positive = np.sum((predicted == 1) & (ground_truth == 0))
            true_negative = np.sum((predicted == 0) & (ground_truth == 0))
            false_negative = np.sum((predicted == 0) & (ground_truth == 1))

            precision = true_positive / (true_positive + false_positive + 1e-8)
            recall = true_positive / (true_positive + false_negative + 1e-8)
            f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
            accuracy = (true_positive + true_negative) / (true_positive + true_negative + false_positive + false_negative)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{accuracy:.2%}")
            col2.metric("Precision", f"{precision:.2%}")
            col3.metric("Recall", f"{recall:.2%}")
            col4.metric("F1 Score", f"{f1_score:.2%}")

    else:
        # Welcome message
        st.info("👈 Configure parameters in the sidebar and click 'Run Detection' to start!")

        st.markdown("""
        ### About This Application

        This application demonstrates **crop anomaly detection** using **hyperspectral imaging** technology.

        **Features:**
        - 🔬 Multiple anomaly detection algorithms (RX Detector, Isolation Forest, Ensemble)
        - 🌿 Calculation of various vegetation indices (NDVI, EVI, SAVI, etc.)
        - 📊 Comprehensive visualization and analysis tools
        - 🎯 Performance metrics and statistical analysis
        - 🧪 Synthetic data generation for testing

        **Use Cases:**
        - Early detection of crop stress (water, nutrients, disease)
        - Precision agriculture monitoring
        - Crop health assessment
        - Agricultural research and development

        **How to Use:**
        1. Configure data generation parameters in the sidebar
        2. Select your preferred detection algorithm
        3. Adjust detection threshold and visualization options
        4. Click "Run Detection" to analyze the data
        5. Explore results through interactive visualizations
        """)


if __name__ == "__main__":
    main()
