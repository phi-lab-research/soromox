"""Prepare direct SE(2) sampling from the complete GVS node chain."""


def prepare_planar_kinematics(owner, operation):
    """Allocate standalone planar node storage for the requested outputs.

    Args:
        owner: Single planar GVS evaluator.
        operation: Pose, Jacobian or both.

    Returns:
        A reusable launch with per-operation workspace.
    """
    recorder = owner._planar_recording
    workspace = recorder.prepare_sampling(
        owner.batch_size, jacobian=operation != "pose"
    )

    def launch(q, s, outputs):
        """Write samples in pose then Jacobian order."""
        nodes = recorder.nodes(workspace, recorder.nominal, q)
        recorder.sample_into(
            nodes,
            (None, None, None),
            s,
            None if operation == "jacobian" else outputs[0],
            None if operation == "pose" else outputs[-1],
        )

    return launch
