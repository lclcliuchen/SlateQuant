"""CPU and CUDA mixed-precision inference with physically packed weights."""

from ._shards import inspect_sharded_model_checkpoint
from .archive import load_bundle, save_bundle
from .budget import (
    PrecisionBudgetResult,
    PrecisionCandidate,
    PrecisionTrial,
    plan_precision_budget,
)
from .calibration import CalibrationResult, calibrate_projection
from .causal import (
    CausalDocument,
    CausalWindow,
    evaluate_calibrated_causal_lm,
    evaluate_causal_lm,
    iter_causal_windows,
)
from .checkpoint import (
    load_model_checkpoint,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    shard_model_checkpoint,
)
from .evaluation import evaluate_projection
from .generation import GreedyToken, iter_cached_greedy
from .model import LinearBinding, ProjectionBindingPlan, plan_projection_bindings
from .model_calibration import (
    LayerCalibrationOptions,
    LayerCalibrationReport,
    ModelCalibrationResult,
    calibrate_model,
    evaluate_calibrated_model,
)
from .prepared import PreparedActivations
from .progressive import (
    ActivationDrift,
    ProgressiveCalibrationResult,
    ProgressiveStageReport,
    calibrate_model_progressively,
)
from .projection import (
    PackedProjection,
    ProjectionShape,
    rank_residual_columns,
    run_projections,
)
from .smoothing import (
    SmoothedProjection,
    SmoothingCalibrationResult,
    SmoothingTrial,
    calibrate_smoothed_projection,
    evaluate_smoothed_projection,
    load_smoothed_projection,
    save_smoothed_projection,
    smoothing_factors,
)

__version__ = "2.0.0"
__all__ = [
    "ActivationDrift",
    "CalibrationResult",
    "CausalDocument",
    "CausalWindow",
    "GreedyToken",
    "LayerCalibrationOptions",
    "LayerCalibrationReport",
    "LinearBinding",
    "ModelCalibrationResult",
    "PackedProjection",
    "PrecisionBudgetResult",
    "PrecisionCandidate",
    "PrecisionTrial",
    "PreparedActivations",
    "ProgressiveCalibrationResult",
    "ProgressiveStageReport",
    "ProjectionBindingPlan",
    "ProjectionShape",
    "SmoothedProjection",
    "SmoothingCalibrationResult",
    "SmoothingTrial",
    "calibrate_model",
    "calibrate_model_progressively",
    "calibrate_projection",
    "calibrate_smoothed_projection",
    "evaluate_calibrated_causal_lm",
    "evaluate_calibrated_model",
    "evaluate_causal_lm",
    "evaluate_projection",
    "evaluate_smoothed_projection",
    "inspect_sharded_model_checkpoint",
    "iter_cached_greedy",
    "iter_causal_windows",
    "load_bundle",
    "load_model_checkpoint",
    "load_smoothed_projection",
    "plan_precision_budget",
    "plan_projection_bindings",
    "rank_residual_columns",
    "run_projections",
    "save_bundle",
    "save_model_checkpoint",
    "save_sharded_model_checkpoint",
    "save_smoothed_projection",
    "shard_model_checkpoint",
    "smoothing_factors",
]
