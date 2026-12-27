"""Use the SDK implementation when available. Keep rc4 rollback isolated."""
from importlib.util import find_spec

if find_spec("geocongoai.gundua_engine.deforestation") is not None:
    from geocongoai.gundua_engine.deforestation import (
        analyze_forest_change_tiled, compute_tile_input_fingerprint, plan_tiled_grid,
    )
else:
    from worker.tiled_forest_change import (
        analyze_forest_change_tiled, compute_tile_input_fingerprint, plan_tiled_grid,
    )

__all__ = ["analyze_forest_change_tiled", "compute_tile_input_fingerprint", "plan_tiled_grid"]
