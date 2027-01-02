"""Controller composition on Warp."""

from tests.execution.feedback_cases import check_feedback, check_mixed_feedback


def test_feedback(device: str) -> None:
    """Check model-based effort and sampled feedback.

    Args:
        device: CPU or CUDA.
    """
    check_feedback("warp", device, lambda x: x.numpy())
    check_mixed_feedback("warp", device, lambda x: x.numpy())
