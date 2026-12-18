"""Signed AUC changes and positive-for-degradation drops."""

import math
from typing import Any, Dict, Optional
from mmctr.core import ContractError


def compare_auc(test_auc: Optional[float], baseline_auc: float) -> Dict[str, Any]:
    """Positive signed deltas mean improvement; relative values are percentages."""
    if not math.isfinite(baseline_auc) or not 0.0 <= baseline_auc <= 1.0:
        raise ContractError("baseline AUC must be finite and in [0, 1]")
    if test_auc is None:
        return dict(
            test_auc=None,
            baseline_test_auc=baseline_auc,
            auc_delta=None,
            auc_absolute_difference=None,
            relative_change_percent=None,
            auc_drop=None,
            relative_drop_percent=None,
            direction="not_evaluable",
        )
    if not math.isfinite(test_auc) or not 0.0 <= test_auc <= 1.0:
        raise ContractError("test AUC must be finite and in [0, 1]")
    delta = test_auc - baseline_auc
    return dict(
        test_auc=test_auc,
        baseline_test_auc=baseline_auc,
        auc_delta=delta,
        auc_absolute_difference=abs(delta),
        relative_change_percent=100.0 * delta / baseline_auc if baseline_auc else None,
        auc_drop=-delta,
        relative_drop_percent=-100.0 * delta / baseline_auc if baseline_auc else None,
        direction="increase" if delta > 0 else ("decrease" if delta < 0 else "equal"),
    )
