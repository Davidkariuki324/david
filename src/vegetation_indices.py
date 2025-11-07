"""
Vegetation Indices Calculator
Compute various spectral indices for crop health assessment
"""

import numpy as np
from typing import Dict, Optional


class VegetationIndices:
    """
    Calculate vegetation indices from hyperspectral data
    """

    def __init__(self, data: np.ndarray, wavelengths: np.ndarray):
        """
        Initialize vegetation indices calculator

        Args:
            data: Hyperspectral data cube (height, width, bands)
            wavelengths: Wavelength values for each band (nm)
        """
        self.data = data
        self.wavelengths = wavelengths
        self.indices = {}

    def _find_nearest_band(self, target_wavelength: float) -> int:
        """
        Find the band index closest to target wavelength

        Args:
            target_wavelength: Target wavelength in nm

        Returns:
            Band index
        """
        idx = np.argmin(np.abs(self.wavelengths - target_wavelength))
        return idx

    def _get_band(self, wavelength: float) -> np.ndarray:
        """
        Get reflectance values for band nearest to wavelength

        Args:
            wavelength: Target wavelength in nm

        Returns:
            2D array of reflectance values
        """
        idx = self._find_nearest_band(wavelength)
        return self.data[:, :, idx]

    def calculate_ndvi(self) -> np.ndarray:
        """
        Normalized Difference Vegetation Index (NDVI)
        NDVI = (NIR - Red) / (NIR + Red)

        Returns:
            NDVI array
        """
        nir = self._get_band(800)  # Near-infrared
        red = self._get_band(670)  # Red

        ndvi = (nir - red) / (nir + red + 1e-8)
        self.indices['NDVI'] = ndvi
        return ndvi

    def calculate_evi(self) -> np.ndarray:
        """
        Enhanced Vegetation Index (EVI)
        EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)

        Returns:
            EVI array
        """
        nir = self._get_band(800)
        red = self._get_band(670)
        blue = self._get_band(470)

        evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1.0)
        self.indices['EVI'] = evi
        return evi

    def calculate_savi(self, L: float = 0.5) -> np.ndarray:
        """
        Soil Adjusted Vegetation Index (SAVI)
        SAVI = (NIR - Red) * (1 + L) / (NIR + Red + L)

        Args:
            L: Soil brightness correction factor (0-1)

        Returns:
            SAVI array
        """
        nir = self._get_band(800)
        red = self._get_band(670)

        savi = (nir - red) * (1 + L) / (nir + red + L + 1e-8)
        self.indices['SAVI'] = savi
        return savi

    def calculate_gndvi(self) -> np.ndarray:
        """
        Green Normalized Difference Vegetation Index (GNDVI)
        GNDVI = (NIR - Green) / (NIR + Green)

        Returns:
            GNDVI array
        """
        nir = self._get_band(800)
        green = self._get_band(550)

        gndvi = (nir - green) / (nir + green + 1e-8)
        self.indices['GNDVI'] = gndvi
        return gndvi

    def calculate_ndre(self) -> np.ndarray:
        """
        Normalized Difference Red Edge (NDRE)
        NDRE = (NIR - RedEdge) / (NIR + RedEdge)

        Returns:
            NDRE array
        """
        nir = self._get_band(800)
        red_edge = self._get_band(720)

        ndre = (nir - red_edge) / (nir + red_edge + 1e-8)
        self.indices['NDRE'] = ndre
        return ndre

    def calculate_cri(self) -> np.ndarray:
        """
        Carotenoid Reflectance Index (CRI)
        CRI = (1/Green) - (1/RedEdge)

        Returns:
            CRI array
        """
        green = self._get_band(550)
        red_edge = self._get_band(700)

        cri = (1 / (green + 1e-8)) - (1 / (red_edge + 1e-8))
        self.indices['CRI'] = cri
        return cri

    def calculate_ari(self) -> np.ndarray:
        """
        Anthocyanin Reflectance Index (ARI)
        ARI = (1/Green) - (1/RedEdge)

        Returns:
            ARI array
        """
        green = self._get_band(550)
        red_edge = self._get_band(700)

        ari = (1 / (green + 1e-8)) - (1 / (red_edge + 1e-8))
        self.indices['ARI'] = ari
        return ari

    def calculate_wbi(self) -> np.ndarray:
        """
        Water Band Index (WBI)
        WBI = R900 / R970

        Returns:
            WBI array
        """
        r900 = self._get_band(900)
        r970 = self._get_band(970)

        wbi = r900 / (r970 + 1e-8)
        self.indices['WBI'] = wbi
        return wbi

    def calculate_pri(self) -> np.ndarray:
        """
        Photochemical Reflectance Index (PRI)
        PRI = (R531 - R570) / (R531 + R570)

        Returns:
            PRI array
        """
        r531 = self._get_band(531)
        r570 = self._get_band(570)

        pri = (r531 - r570) / (r531 + r570 + 1e-8)
        self.indices['PRI'] = pri
        return pri

    def calculate_mcari(self) -> np.ndarray:
        """
        Modified Chlorophyll Absorption Ratio Index (MCARI)
        MCARI = [(R700 - R670) - 0.2 * (R700 - R550)] * (R700 / R670)

        Returns:
            MCARI array
        """
        r700 = self._get_band(700)
        r670 = self._get_band(670)
        r550 = self._get_band(550)

        mcari = ((r700 - r670) - 0.2 * (r700 - r550)) * (r700 / (r670 + 1e-8))
        self.indices['MCARI'] = mcari
        return mcari

    def calculate_tcari(self) -> np.ndarray:
        """
        Transformed Chlorophyll Absorption Reflectance Index (TCARI)
        TCARI = 3 * [(R700 - R670) - 0.2 * (R700 - R550) * (R700 / R670)]

        Returns:
            TCARI array
        """
        r700 = self._get_band(700)
        r670 = self._get_band(670)
        r550 = self._get_band(550)

        tcari = 3 * ((r700 - r670) - 0.2 * (r700 - r550) * (r700 / (r670 + 1e-8)))
        self.indices['TCARI'] = tcari
        return tcari

    def calculate_all_indices(self) -> Dict[str, np.ndarray]:
        """
        Calculate all available vegetation indices

        Returns:
            Dictionary of index name to array
        """
        self.calculate_ndvi()
        self.calculate_evi()
        self.calculate_savi()
        self.calculate_gndvi()
        self.calculate_ndre()
        self.calculate_cri()
        self.calculate_ari()
        self.calculate_wbi()
        self.calculate_pri()
        self.calculate_mcari()
        self.calculate_tcari()

        return self.indices

    def get_index_stack(self) -> np.ndarray:
        """
        Stack all calculated indices into a single array

        Returns:
            3D array (height, width, n_indices)
        """
        if not self.indices:
            self.calculate_all_indices()

        indices_list = [self.indices[key] for key in sorted(self.indices.keys())]
        return np.stack(indices_list, axis=2)
