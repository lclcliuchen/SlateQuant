"""CPU and CUDA mixed-precision inference with physically packed weights."""

from ._shards import ShardPublicationDurabilityError, inspect_sharded_model_checkpoint
from .archive import load_bundle, save_bundle
from .bundle_comparison import compare_bundles
from .benchmark import benchmark_projection
from .budget import (
    PrecisionBudgetEstimate,
    PrecisionBudgetResult,
    PrecisionCandidate,
    PrecisionTrial,
    estimate_precision_budget,
    plan_precision_budget,
)
from .cached_benchmark import benchmark_cached_continuation
from .calibration import CalibrationResult, calibrate_projection
from .causal import (
    CausalDocument,
    CausalWindow,
    compare_causal_lm,
    evaluate_calibrated_causal_lm,
    evaluate_causal_lm,
    iter_causal_windows,
)
from .checkpoint import (
    load_model_checkpoint,
    load_verified_model_checkpoint,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    shard_model_checkpoint,
)
from .checkpoint_comparison import compare_model_checkpoints
from .checkpoint_counts import CheckpointBudget
from .checkpoint_inspection import inspect_model_checkpoint
from .evaluation import evaluate_projection
from .generation import GreedyToken, ScoredToken, iter_cached_greedy, iter_cached_scores
from .model import LinearBinding, ProjectionBindingPlan, plan_projection_bindings
from .model_calibration import (
    LayerCalibrationOptions,
    LayerCalibrationReport,
    ModelCalibrationResult,
    calibrate_model,
    evaluate_calibrated_model,
)
from .prepared import PreparedActivations
from .profile_archive import load_input_profiles, save_input_profiles
from .profile_origin import ProfileOrigin
from .profile_selection import bind_input_profiles
from .profiles import (
    LayerInputProfile,
    merge_input_profiles,
    profile_model_inputs,
    rank_profile_columns,
)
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
from .split_validation import VerifiedTokenSplit, open_token_split, verify_token_split
from .stock_blocks import StockBlockPlan
from .stock_budget import (
    StockBudgetResult,
    StockPrecisionPlan,
    estimate_stock_budget,
    plan_stock_budget,
)
from .stock_calibration import pack_stock_checkpoint
from .stock_evaluation import iter_stock_token_documents, score_stock_checkpoint
from .stock_export import StockExport, StockFile, save_stock_model
from .stock_import import load_stock_model, load_verified_stock_model
from .stock_inspection import inspect_stock_model
from .stock_profiles import profile_stock_inputs
from .stock_sensitivity import analyze_stock_sensitivity
from .stock_smoothing import (
    SmoothedStockModel,
    SmoothingValidationError,
    StockScale,
    StockSmoothingGroup,
    StockSmoothingPlan,
    inspect_stock_smoothing,
    smooth_stock_model,
    stock_smoothing_groups,
)
from .stock_validation import StockLogitCheck, StockLogitReport
from .text_codec import LocalTokenizer
from .text_corpus import TextFormat, iter_text_documents
from .text_preparation import TextPreparation, TokenFile, prepare_text_documents
from .token_split import (
    TokenPartitions,
    TokenSplit,
    TokenSplitReport,
    split_token_documents,
)

__version__ = "3.0.0"
__all__ = [
    "CheckpointBudget",
    "ActivationDrift",
    "CalibrationResult",
    "CausalDocument",
    "CausalWindow",
    "GreedyToken",
    "LayerCalibrationOptions",
    "LayerCalibrationReport",
    "LayerInputProfile",
    "LinearBinding",
    "LocalTokenizer",
    "ModelCalibrationResult",
    "PackedProjection",
    "PrecisionBudgetEstimate",
    "PrecisionBudgetResult",
    "PrecisionCandidate",
    "PrecisionTrial",
    "PreparedActivations",
    "ProfileOrigin",
    "ProgressiveCalibrationResult",
    "ProgressiveStageReport",
    "ProjectionBindingPlan",
    "ProjectionShape",
    "ScoredToken",
    "ShardPublicationDurabilityError",
    "SmoothedProjection",
    "SmoothedStockModel",
    "SmoothingCalibrationResult",
    "SmoothingTrial",
    "SmoothingValidationError",
    "StockBlockPlan",
    "StockBudgetResult",
    "StockExport",
    "StockFile",
    "StockLogitCheck",
    "StockLogitReport",
    "StockPrecisionPlan",
    "StockScale",
    "StockSmoothingGroup",
    "StockSmoothingPlan",
    "TextFormat",
    "TextPreparation",
    "TokenFile",
    "TokenPartitions",
    "TokenSplit",
    "TokenSplitReport",
    "VerifiedTokenSplit",
    "analyze_stock_sensitivity",
    "benchmark_cached_continuation",
    "benchmark_projection",
    "bind_input_profiles",
    "calibrate_model",
    "calibrate_model_progressively",
    "calibrate_projection",
    "calibrate_smoothed_projection",
    "compare_bundles",
    "compare_causal_lm",
    "compare_model_checkpoints",
    "estimate_precision_budget",
    "estimate_stock_budget",
    "evaluate_calibrated_causal_lm",
    "evaluate_calibrated_model",
    "evaluate_causal_lm",
    "evaluate_projection",
    "evaluate_smoothed_projection",
    "inspect_model_checkpoint",
    "inspect_sharded_model_checkpoint",
    "inspect_stock_model",
    "inspect_stock_smoothing",
    "iter_cached_greedy",
    "iter_cached_scores",
    "iter_causal_windows",
    "iter_stock_token_documents",
    "iter_text_documents",
    "load_bundle",
    "load_input_profiles",
    "load_model_checkpoint",
    "load_verified_model_checkpoint",
    "load_smoothed_projection",
    "load_stock_model",
    "load_verified_stock_model",
    "merge_input_profiles",
    "open_token_split",
    "pack_stock_checkpoint",
    "plan_precision_budget",
    "plan_projection_bindings",
    "plan_stock_budget",
    "prepare_text_documents",
    "profile_model_inputs",
    "profile_stock_inputs",
    "rank_profile_columns",
    "rank_residual_columns",
    "run_projections",
    "save_bundle",
    "save_input_profiles",
    "save_model_checkpoint",
    "save_sharded_model_checkpoint",
    "save_smoothed_projection",
    "save_stock_model",
    "score_stock_checkpoint",
    "shard_model_checkpoint",
    "smooth_stock_model",
    "smoothing_factors",
    "split_token_documents",
    "stock_smoothing_groups",
    "verify_token_split",
]
