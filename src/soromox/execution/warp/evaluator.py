"""Prepared Warp operations for individual rods and batches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from ..types import KinematicsOperation
from .common.native import array
from .common.recorded import RecordedViews

if TYPE_CHECKING:
    from .gvs.operands import GVSOperandSource
    from .gvs.parameters import PreparedGVSParameters
    from .pcs.operands import PCSOperandSource

    _Model = GVSOperandSource | PCSOperandSource
    _Rows = wp.array | Sequence[wp.array]


@dataclass(frozen=True, slots=True)
class DynamicsTerms:
    """Generalized inertia, velocity bias and gravity, including base velocities.

    Attributes:
        inertia: Mass matrices shaped (E, Nv, Nv).
        bias: Velocity bias forces shaped (E, Nv).
        gravity: Gravity terms shaped (E, Nv).
    """

    inertia: wp.array
    bias: wp.array
    gravity: wp.array
    _history: _History | None = field(default=None, repr=False)
    _index: int = field(default=0, repr=False)


class Kinematics(NamedTuple):
    """Sample arrays in the world frame. Unrequested fields are None.

    Attributes:
        poses: Planar poses (E, S, 3) or spatial transforms (E, S, 4, 4).
        inertial_jacobians: Inertial Jacobians (E, S, 3 or 6, Nv).
    """

    poses: wp.array | None
    inertial_jacobians: wp.array | None


class _History(NamedTuple):
    """Configuration, parameter and node bindings of a particular tape evaluation."""

    owner: WarpEvaluator
    tape: wp.Tape
    launch_index: int
    launch: object
    joint_q: Sequence
    parameters: tuple
    nodes: list


def _check(value: wp.array, shape: tuple[int, ...], device: wp.Device) -> None:
    """Validate a native buffer before dispatch.

    Args:
        value: Caller-supplied array.
        shape: Required dimensions.
        device: Prepared device.

    Returns:
        None. Raises ValueError on a layout mismatch.
    """
    if (
        not isinstance(value, wp.array)
        or value.shape != shape
        or value.dtype != wp.float64
        or value.device != device
        or not value.is_contiguous
    ):
        raise ValueError(
            f"Expected contiguous FP64 Warp array of shape {shape} on {device}"
        )


def _forward() -> None:
    """Reject accidental recording of forward kernels.

    Returns:
        None. Raises RuntimeError when a tape is active.
    """
    if wp._src.context.runtime.tape is not None:
        raise RuntimeError(
            "Forward launches cannot run on a tape. Use record or record_from."
        )


class WarpEvaluator:
    """Prepare native Warp operations for a shared model or ordered rods."""

    def __init__(
        self, model: _Model, *, device: wp.DeviceLike = None, batch_size: int = 1
    ) -> None:
        """Bind a model to a dense batch on a Warp device.

        Args:
            model: PlanarPCS, PCS or GVS model.
            device: Warp device or alias. Defaults to Warp's current device.
            batch_size: Positive number of rows sharing this model.

        Returns:
            None. Individual operations allocate their workspaces at preparation.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._recording = hasattr(model, "_supports_warp_strain")
        if self._recording:
            if not model._supports_warp_strain:
                raise NotImplementedError(
                    "GVS strain requires a native Warp implementation"
                )
            from .gvs import native
        elif hasattr(model, "active_strain_indices"):
            from .pcs import native
        else:
            raise TypeError("Expected PlanarPCS, PCS or GVS")
        self._native = native
        self.model = model
        self.device = wp.get_device(device)
        self.batch_size = batch_size
        self._rods = None

    @classmethod
    def from_models(
        cls, models: Sequence[_Model], *, device: wp.DeviceLike = None
    ) -> WarpEvaluator:
        """Prepare a group with one input row and one result per rod.

        Args:
            models: Nonempty sequence of models from the same family.
            device: Common Warp device or alias.

        Returns:
            Evaluator for ordered sequences, allowing unequal sizes and bases.
        """
        models = tuple(models)
        if not models:
            raise ValueError("Provide at least one rod")
        group = cls(models[0], device=device)
        rods = {}
        for m in models:
            if id(m) not in rods:
                rods[id(m)] = cls(m, device=group.device)
        group._rods = tuple(rods[id(m)] for m in models)
        if any(r._native is not group._native for r in group._rods):
            raise ValueError("Group PCS and GVS models separately")
        group.batch_size = len(models)
        return group

    @property
    def supports_recording(self) -> bool:
        """Report whether the selected model family supports native dynamics AD.

        Returns:
            True for GVS.
        """
        return self._recording

    @cached_property
    def _recorders(self):
        """Prepare the shared GVS operand bindings once.

        Returns:
            Single-rod evaluators in batch order.
        """
        from .gvs import DifferentiableGVSDynamics

        if self._rods:
            return tuple(r._recorders[0] for r in self._rods)
        recorder = DifferentiableGVSDynamics(
            self._native.operands(self.model, self.device),
            device=self.device,
            floating=self.model.floating_base,
        )
        return (recorder,) * self.batch_size

    def prepare_dynamics_terms(self) -> DynamicsEvaluator:
        """Prepare inertia, velocity bias and gravity evaluation.

        Returns:
            Operation with reusable forward workspace and optional GVS recording.
        """
        return DynamicsEvaluator(self)

    def prepare_kinematics(
        self,
        *,
        material_points: ArrayLike | Sequence[ArrayLike] | None = None,
        num_samples: int | None = None,
        outputs: KinematicsOperation = "both",
    ) -> KinematicsEvaluator:
        """Prepare fixed material samples or runtime distances.

        Args:
            material_points: Reference distances in meters, one vector per model
                for from_models. Length changes preserve each segment fraction.
            num_samples: Count of runtime distances per rod instead of fixed points.
            outputs: "pose", "jacobian" or "both".

        Returns:
            Operation for forward launches and GVS material point recordings.
        """
        if outputs not in ("pose", "jacobian", "both"):
            raise ValueError("Expected pose, jacobian or both")
        if (material_points is None) == (num_samples is None):
            raise ValueError("Specify exactly one of material_points or num_samples")
        return KinematicsEvaluator(self, material_points, num_samples, outputs)


class DynamicsEvaluator:
    """Prepared native dynamics operation."""

    def __init__(self, owner: WarpEvaluator) -> None:
        """Allocate a reusable forward pipeline.

        Args:
            owner: Parent WarpEvaluator.

        Returns:
            None. Recording layouts are cached on first use.
        """
        self.owner = owner
        self._batches = {}
        if owner._rods:
            self._children = [r.prepare_dynamics_terms() for r in owner._rods]
            return
        m, n = owner.model, owner.batch_size
        self._q = (n, m.num_coordinates)
        self._v = (n, m.num_velocities)
        self._matrix = (*self._v, m.num_velocities)
        self._launch = owner._native.dynamics(m, n, owner.device)
        if owner.supports_recording and n > 1:
            self._rows = [
                RecordedViews(range(0, n * d, d), [(1, d)] * n, device=owner.device)
                for d in (m.num_coordinates, m.num_velocities)
            ]

    @property
    def supports_recording(self) -> bool:
        """Report whether the prepared dynamics can run on a tape.

        Returns:
            True for GVS.
        """
        return self.owner.supports_recording

    def allocate_outputs(self) -> DynamicsTerms | list[DynamicsTerms]:
        """Allocate reusable dynamics buffers.

        Returns:
            DynamicsTerms for a dense input or a list in model order.
        """
        if self.owner._rods:
            return [c.allocate_outputs() for c in self._children]
        return DynamicsTerms(
            *(
                wp.empty(shape, dtype=wp.float64, device=self.owner.device)
                for shape in (self._matrix, self._v, self._v)
            )
        )

    def launch(
        self,
        joint_q: _Rows,
        joint_qd: _Rows,
        outputs: DynamicsTerms | Sequence[DynamicsTerms],
    ) -> None:
        """Write dynamics terms using the reusable forward workspace.

        Args:
            joint_q: Configurations (E, Nq) or ordered one-row arrays.
            joint_qd: Velocities (E, Nv) or ordered one-row arrays.
            outputs: Buffers matching allocate_outputs().

        Returns:
            None. Enqueues work on the current stream of the bound device.
        """
        _forward()
        if self.owner._rods:
            for c, q, v, out in zip(
                self._children, joint_q, joint_qd, outputs, strict=True
            ):
                c.launch(q, v, out)
            return
        device = self.owner.device
        _check(joint_q, self._q, device)
        _check(joint_qd, self._v, device)
        _check(outputs.inertia, self._matrix, device)
        _check(outputs.bias, self._v, device)
        _check(outputs.gravity, self._v, device)
        buffers = (outputs.inertia, outputs.bias, outputs.gravity)
        if wp.get_device() is device:
            self._launch(joint_q, joint_qd, buffers)
        else:
            with wp.ScopedDevice(device):
                self._launch(joint_q, joint_qd, buffers)

    def record(
        self,
        joint_q: _Rows,
        joint_qd: _Rows,
        *,
        parameters: PreparedGVSParameters
        | Sequence[PreparedGVSParameters | None]
        | None = None,
        retain_kinematics: bool = False,
    ) -> DynamicsTerms | list[DynamicsTerms]:
        """Record GVS dynamics with independent storage on the active tape.

        Keep inputs unchanged through backward.

        Args:
            joint_q: Configurations (E, Nq) or ordered one-row arrays.
            joint_qd: Velocities (E, Nv) or ordered one-row arrays.
            parameters: Shared prepared GVS parameters or one bundle per model.
            retain_kinematics: Retain node states for record_from().

        Returns:
            Fresh DynamicsTerms or a list in model order.
        """
        from .gvs import DifferentiableGVSDynamicsBatch

        owner = self.owner
        if not self.supports_recording:
            raise NotImplementedError("PCS dynamics recording is unavailable")
        tape = wp._src.context.runtime.tape
        if tape is None:
            raise RuntimeError("record requires an active wp.Tape")
        n = owner.batch_size
        if owner._rods:
            q, v = tuple(joint_q), tuple(joint_qd)
            params = (None,) * n if parameters is None else tuple(parameters)
        else:
            _check(joint_q, self._q, owner.device)
            _check(joint_qd, self._v, owner.device)
            if n == 1:
                q, v = (joint_q,), (joint_qd,)
            else:
                q = self._rows[0].bind(joint_q, references=True)
                v = self._rows[1].bind(joint_qd, references=True)
            params = (parameters,) * n
        if retain_kinematics not in self._batches:
            self._batches[retain_kinematics] = DifferentiableGVSDynamicsBatch(
                owner._recorders,
                retain_kinematics=retain_kinematics,
                _dense=not owner._rods,
            )
        batch = self._batches[retain_kinematics]
        results = batch.evaluate(q, v, parameters=params, output_references=True)
        if owner._rods:
            nodes = [r[3:] for r in results] if retain_kinematics else None
        else:
            terms, nodes = results
        history = (
            _History(
                owner, tape, len(tape.launches) - 1, tape.launches[-1], q, params, nodes
            )
            if retain_kinematics
            else None
        )
        if owner._rods:
            return [
                DynamicsTerms(*(a.array() for a in r[:3]), history, i)
                for i, r in enumerate(results)
            ]
        return DynamicsTerms(*terms, history)


class KinematicsEvaluator:
    """Prepared pose and inertial Jacobian operation."""

    def __init__(
        self,
        owner: WarpEvaluator,
        points: ArrayLike | Sequence[ArrayLike] | None,
        count: int | None,
        operation: KinematicsOperation,
    ) -> None:
        """Prepare the requested sample topology.

        Args:
            owner: Parent WarpEvaluator.
            points: Fixed reference distances or None.
            count: Number of runtime samples or None.
            operation: Pose, Jacobian or both.

        Returns:
            None. Allocates reusable forward workspaces.
        """
        self.owner = owner
        self._operation = operation
        self._points = points
        if owner._rods:
            sets = [None] * owner.batch_size if points is None else points
            self._children = [
                KinematicsEvaluator(r, p, count, operation)
                for r, p in zip(owner._rods, sets, strict=True)
            ]
            return
        m, n, device = owner.model, owner.batch_size, owner.device
        self._s = None
        if points is not None:
            points = np.array(points, dtype=np.float64)
            lengths = m.segment_lengths if owner.supports_recording else m.L
            if (
                points.ndim != 1
                or not points.size
                or not np.isfinite(points).all()
                or np.any(points < 0)
                or np.any(points > np.sum(np.asarray(lengths)))
            ):
                raise ValueError(
                    "Material points must be finite and inside the reference rod"
                )
            self._points = points
            count = len(points)
            self._s = array(np.broadcast_to(points, (n, count)), device)
        if type(count) is not int or count < 1:
            raise ValueError("num_samples must be a positive integer")
        planar = m.is_planar
        self._q = (n, m.num_coordinates)
        self._samples = (n, count)
        self._poses = (n, count, 3) if planar else (n, count, 4, 4)
        self._jac = (n, count, 3 if planar else 6, m.num_velocities)
        self._launch = owner._native.kinematics(m, n, device, count, operation)

    def allocate_outputs(self) -> Kinematics | list[Kinematics]:
        """Allocate only the requested public sample arrays.

        Returns:
            Kinematics or a list of Kinematics in model order.
        """
        if self.owner._rods:
            return [c.allocate_outputs() for c in self._children]
        device = self.owner.device
        return Kinematics(
            None
            if self._operation == "jacobian"
            else wp.empty(self._poses, dtype=wp.float64, device=device),
            None
            if self._operation == "pose"
            else wp.empty(self._jac, dtype=wp.float64, device=device),
        )

    def launch(
        self,
        joint_q: _Rows,
        outputs: Kinematics | Sequence[Kinematics],
        *,
        s: _Rows | None = None,
    ) -> None:
        """Write poses and/or inertial Jacobians at the selected samples.

        Args:
            joint_q: Configurations (E, Nq) or one row per model.
            outputs: Buffers matching allocate_outputs().
            s: Distances (E, S) in meters, required only for runtime samples.

        Returns:
            None. Writes the requested outputs on the current stream.
        """
        _forward()
        if self.owner._rods:
            samples = [None] * len(self._children) if s is None else s
            for c, q, out, distances in zip(
                self._children, joint_q, outputs, samples, strict=True
            ):
                c.launch(q, out, s=distances)
            return
        device = self.owner.device
        _check(joint_q, self._q, device)
        if self._s is not None:
            if s is not None:
                raise ValueError("Material points are already specified")
            s = self._s
        else:
            _check(s, self._samples, device)
        if self._operation != "jacobian":
            _check(outputs.poses, self._poses, device)
        if self._operation != "pose":
            _check(outputs.inertial_jacobians, self._jac, device)
        if self._operation == "both":
            buffers = outputs
        elif self._operation == "pose":
            buffers = (outputs.poses,)
        else:
            buffers = (outputs.inertial_jacobians,)
        if wp.get_device() is device:
            self._launch(joint_q, s, buffers)
        else:
            with wp.ScopedDevice(device):
                self._launch(joint_q, s, buffers)

    @property
    def supports_recording(self) -> bool:
        """Report support for sampling retained node history.

        Returns:
            True for GVS material points.
        """
        return self.owner.supports_recording and self._points is not None

    @cached_property
    def _sampler(self):
        """Prepare the matching recorded sample layout.

        Returns:
            GVS batch sampler sharing its parent's recording operands.
        """
        from .gvs import DifferentiableGVSKinematics, DifferentiableGVSKinematicsBatch

        owner = self.owner
        if owner._rods:
            samplers = [
                DifferentiableGVSKinematics(c.owner.model, c._points, d)
                for c, d in zip(self._children, owner._recorders, strict=True)
            ]
        else:
            samplers = [
                DifferentiableGVSKinematics(
                    owner.model, self._points, owner._recorders[0]
                )
            ] * owner.batch_size
        return DifferentiableGVSKinematicsBatch(samplers, _dense=not owner._rods)

    def record_from(
        self, dynamics: DynamicsTerms | Sequence[DynamicsTerms]
    ) -> Kinematics | list[Kinematics]:
        """Sample a particular recorded GVS state on the same active tape.

        Args:
            dynamics: Result of record(..., retain_kinematics=True) from this evaluator.

        Returns:
            Recorded Kinematics or a list in model order.
        """
        if not self.supports_recording:
            raise NotImplementedError("Recording requires GVS material points")
        results = dynamics if self.owner._rods else (dynamics,)
        if len(results) != (self.owner.batch_size if self.owner._rods else 1):
            raise ValueError("Expected one dynamics result per model")
        h = results[0]._history
        if (
            h is None
            or h.owner is not self.owner
            or h.tape is not wp._src.context.runtime.tape
            or len(h.tape.launches) <= h.launch_index
            or h.tape.launches[h.launch_index] is not h.launch
            or any(r._history is not h or r._index != i for i, r in enumerate(results))
        ):
            raise ValueError("Expected retained dynamics from this evaluator and tape")
        samples = self._sampler.evaluate(h.joint_q, h.nodes, parameters=h.parameters)
        if not self.owner._rods:
            samples = (samples,)
        outputs = [
            Kinematics(
                p if self._operation != "jacobian" else None,
                j if self._operation != "pose" else None,
            )
            for p, j in samples
        ]
        return outputs if self.owner._rods else outputs[0]
