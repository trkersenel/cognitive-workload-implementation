"""Baseline of Kosch et al. (2018): distance to the known target and a linear SVM."""

from __future__ import annotations

import numpy as np
from imblearn.pipeline import Pipeline

from src.contracts import FloatArray, GazeSegment
from src.data.preprocessing import minmax_normalize
from src.features.gaze_features import euclidean_distance, moving_average
from src.models.classifier import SvmEstimator, build_svm


class KoschEstimator(SvmEstimator):
    """Min-max scaling by the target -> distance -> moving average -> linear SVM.

    The features are the smoothed distance signal itself, 6000 values for a trial of 24 s.
    """

    name = "kosch"
    requires_target = True
    needs_even_sampling = True

    def extract_features(
        self,
        gaze: GazeSegment,
        target_xy: FloatArray | None = None,
        scale_xy: FloatArray | None = None,
    ) -> FloatArray:
        if target_xy is None:
            raise ValueError("The Kosch model needs the target path")
        reference = target_xy if scale_xy is None else scale_xy
        distance = euclidean_distance(
            minmax_normalize(gaze.xy, reference), minmax_normalize(target_xy, reference)
        )
        step_s = float(np.median(np.diff(gaze.timestamps_s)))
        window = max(1, round(self.config.get("preprocessing.moving_average_window_s") / step_s))
        return moving_average(
            distance,
            window,
            self.config.get("preprocessing.moving_average_stride"),
            self.config.get("preprocessing.moving_average_edges"),
        )

    def _new_svm(self) -> Pipeline:
        return build_svm(
            self.config.get("kosch.svm_kernel"),
            self.config.get("kosch.svm_c"),
            self.config.get("kosch.standardize"),
            self.config.get("random_seed"),
        )
