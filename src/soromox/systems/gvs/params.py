"""Typed dynamic parameters for the geometric variable-strain system."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import ClassVar, Self

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array, ensure_compile_time_eval

from soromox.systems.components import (
    ContinuumLinkParams,
    CrossSectionParams,
    IsotropicMaterial,
    JointParams,
    RodConstitutiveLaw,
    RodCrossSectionProperties,
    SectionalLinearMaterial,
    StrandCrossSection,
    TorsionRodModel,
    TransverseShearRodModel,
    spatial_inertia,
)
from soromox.systems.components.cross_sections import (
    evaluate_section_dimensions,
)
from soromox.systems.gvs.primitives import Joint
from soromox.systems.gvs.strain_parameterization import (
    FixedBasisStrainParameterization,
    StrainParameterization,
)
from soromox.systems.gvs.strain_parameterization._layout import (
    coordinate_order,
    parameterization_layout,
)
from soromox.systems.gvs.structures import GVSStructure
from soromox.systems.params import (
    BaseSoftRobotParams,
    BaseSystemParams,
    _as_eager_numpy,
    _contains_tracer,
)

from . import _helicoidal_reduction
from ._material import projected_matrices

__all__ = [
    "GVSParams",
    "GVSSegmentParams",
    "GVSLinkParams",
    "GVSJointParams",
    "HelicoidalBackboneParams",
    "HelicoidalHelixParams",
]


class _PackedGVSParams(BaseSoftRobotParams):
    """Derived batched parameters for the cached fixed-basis execution layout.

    Attributes:
        link: Batched continuum-link parameters. Link stiffness and damping use
            the padded generalized-coordinate dimension configured by the GVS
            structure.
        joint: Batched joint stiffness and damping matrices using the same
            padded generalized-coordinate dimension as ``link``.
        gravity: Gravity vector with shape ``(3,)`` in the world frame.
    """

    is_planar: ClassVar[bool] = False

    link: ContinuumLinkParams
    joint: JointParams

    def validate_structure(self) -> None:
        """Validate intrinsic GVS parameter structure.

        Returns:
            ``None`` after successful validation.

        Raises:
            ValueError: If a component shape is invalid, link and joint batch
                shapes disagree, reference strains do not have six components,
                or the gravity array has an invalid shape.
        """
        self.link.validate_structure()
        self.joint.validate_structure()
        num_segments = self.link.length.shape[0]
        if self.link.reference_strain.shape != (num_segments, 6):
            raise ValueError(
                "link.reference_strain must have shape "
                f"({num_segments}, 6), got {self.link.reference_strain.shape}."
            )
        if self.joint.stiffness.shape[0] != num_segments:
            raise ValueError("joint params must contain one matrix per segment.")
        if self.joint.stiffness.shape != self.link.stiffness.shape:
            raise ValueError(
                "GVS link and joint matrices must use the same padded shape."
            )
        gravity = jnp.asarray(self.gravity)
        if gravity.shape != (3,):
            raise ValueError(f"gravity must have shape (3,), got {gravity.shape}.")

    def validate_values(self) -> None:
        """Validate eager GVS component values.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        self.link.validate_values()
        self.joint.validate_values()

    def validate_structure_compatibility(self, structure: GVSStructure) -> None:
        """Validate dynamic array shapes against a static padded GVS layout.

        Args:
            structure: Static :class:`GVSStructure` defining the number of
                segments, basis DOFs, cross-section coefficient packing, and
                quadrature padding.

        Returns:
            ``None`` after successful validation.

        Raises:
            TypeError: If ``structure`` is not a :class:`GVSStructure`.
            ValueError: If the structure is empty or any parameter batch,
                padded matrix, cross-section coefficient array, basis DOF, or
                quadrature setting is structurally inconsistent.
        """

        if not isinstance(structure, GVSStructure):
            raise TypeError("structure must be a GVSStructure instance.")
        if not structure.segments:
            raise ValueError("GVS requires at least one segment.")
        num_segments = len(structure.segments)
        if self.link.length.shape != (num_segments,):
            raise ValueError(f"link params must contain {num_segments} links.")
        expected_coefficients = max(
            sum(segment.link.cross_section_profile_parameter_counts)
            for segment in structure.segments
        )
        expected_cross_section_shape = (num_segments, expected_coefficients)
        if self.link.cross_section.coefficients.shape != expected_cross_section_shape:
            raise ValueError(
                "link.cross_section.coefficients must have shape "
                f"{expected_cross_section_shape}, got "
                f"{self.link.cross_section.coefficients.shape}."
            )
        joint_dofs = [
            Joint.DICT_JOINT_TYPE_DOF[segment.joint.type]
            for segment in structure.segments
        ]
        link_dofs = [segment.link_dof for segment in structure.segments]
        for segment in structure.segments:
            segment.link.__check_init__()
        required_max_dof = max(joint_dofs + link_dofs)
        max_dof = (
            int(self.link.stiffness.shape[-1])
            if structure.max_dof is None
            else structure.max_dof
        )
        if max_dof < required_max_dof:
            raise ValueError(
                f"max_dof={max_dof} is smaller than required DOF {required_max_dof}."
            )
        expected = (num_segments, max_dof, max_dof)
        for owner, value in (
            ("link.stiffness", self.link.stiffness),
            ("link.damping", self.link.damping),
            ("joint.stiffness", self.joint.stiffness),
            ("joint.damping", self.joint.damping),
        ):
            if value.shape != expected:
                raise ValueError(
                    f"{owner} must have shape {expected}, got {value.shape}."
                )
        for index, segment in enumerate(structure.segments):
            if segment.num_gauss_points < 5:
                raise ValueError(
                    f"GVS segment {index} requires at least 5 Gauss points."
                )
            if (
                structure.max_num_gauss_points is not None
                and structure.max_num_gauss_points < segment.num_gauss_points
            ):
                raise ValueError(
                    "max_num_gauss_points must cover every segment quadrature rule."
                )

    def validate_value_compatibility(self, structure: GVSStructure) -> None:
        """Validate concrete geometry values against the static GVS layout.

        Args:
            structure: Static segment geometry and profile layout.

        Returns:
            None. Raises ValueError for nonpositive active dimensions or
            hollow profiles without a positive cavity at either endpoint.
        """

        coefficients = np.asarray(self.link.cross_section.coefficients)
        for index, segment in enumerate(structure.segments):
            count = sum(segment.link.cross_section_profile_parameter_counts)
            active_coefficients = coefficients[index, :count]
            if not bool(np.all(active_coefficients > 0.0)):
                raise ValueError(
                    "Active cross-section coefficients must be strictly positive "
                    f"for GVS segment {index}."
                )
            if segment.link.hollow:
                _, inner = evaluate_section_dimensions(
                    segment.link.cross_section_geometry,
                    active_coefficients,
                    segment.link.cross_section_profile_types,
                    segment.link.cross_section_profile_parameter_counts,
                    jnp.array([0.0, 1.0]),
                    hollow=True,
                )
                if not bool(jnp.all(inner > 0)):
                    raise ValueError(
                        f"wall_thickness must leave a positive cavity at both ends of GVS segment {index}."
                    )


class GVSJointParams(BaseSystemParams):
    """Unpadded matrices for one joint, shape ``(joint_dof, joint_dof)``."""

    stiffness: Array
    damping: Array

    def __check_init__(self) -> None:
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        for name in ("stiffness", "damping"):
            object.__setattr__(self, name, jnp.asarray(getattr(self, name)))
        self.validate_for_update()

    def _normalize_replacement(self, name: str, value: object) -> object:
        """Normalize a replacement parameter leaf.

        Args:
            name: Parameter field name.
            value: Replacement value to normalize before validation.

        Returns:
            Normalized replacement value suitable for the parameter PyTree.
        """
        return jnp.asarray(value)

    def _as_batch(self) -> JointParams:
        """Single-row batched parameter adapter for the shared validation and execution
        layout.

        Returns:
            Single-row batched parameter adapter for the shared validation and execution
            layout.
        """
        return JointParams(self.stiffness[None], self.damping[None])

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        self._as_batch().validate_structure()

    def validate_values(self) -> None:
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        self._as_batch().validate_values()


class GVSLinkParams(BaseSystemParams):
    """Physical parameters for one link, without execution padding.

    Length and density are scalars; reference strain has shape ``(6,)`` and
    cross-section coefficients have shape ``(coefficient_count,)``. ``material``
    stores physical elastic and viscous properties. Material-backed links leave
    ``stiffness`` and ``damping`` unset; constant matrices for fixed-basis fields are
    derived during preparation. Fixed-basis links may instead retain editable
    generalized matrices of shape ``(link_dof, link_dof)`` in public order.

    Optional sectional inertia has shape ``(6, 6)`` or ``(quadrature_nodes, 6,
    6)``; tip inertia has shape ``(6, 6)``. The optional sectional inertia mask
    is a scalar boolean and supports fixed-layout numeric updates.
    """

    length: Array
    density: Array
    reference_strain: Array
    cross_section_coefficients: Array
    stiffness: Array | None = None
    damping: Array | None = None
    material: IsotropicMaterial | SectionalLinearMaterial | None = None
    sectional_inertia: Array | None = None
    sectional_inertia_mask: Array | None = None
    tip_inertia: Array | None = None

    def __check_init__(self) -> None:
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        for item in fields(self):
            value = getattr(self, item.name)
            if value is not None and item.name != "material":
                object.__setattr__(self, item.name, jnp.asarray(value))
        self.validate_for_update()

    def _normalize_replacement(self, name: str, value: object) -> object:
        """Normalize a replacement parameter leaf.

        Args:
            name: Parameter field name.
            value: Replacement value to normalize before validation.

        Returns:
            Normalized replacement value suitable for the parameter PyTree.
        """
        return value if name == "material" or value is None else jnp.asarray(value)

    def _as_batch(self) -> ContinuumLinkParams:
        """Single-row batched parameter adapter for the shared validation and execution
        layout.

        Returns:
            Single-row batched parameter adapter for the shared validation and execution
            layout.
        """
        values = {
            item.name: None
            if getattr(self, item.name) is None
            else getattr(self, item.name)[None]
            for item in fields(self)
            if item.name
            not in ("cross_section_coefficients", "material", "stiffness", "damping")
        }
        return ContinuumLinkParams(
            **values,
            stiffness=jnp.zeros((1, 0, 0))
            if self.stiffness is None
            else self.stiffness[None],
            damping=jnp.zeros((1, 0, 0))
            if self.damping is None
            else self.damping[None],
            cross_section=CrossSectionParams(self.cross_section_coefficients[None]),
        )

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        if self.material is not None:
            if not isinstance(
                self.material, (IsotropicMaterial, SectionalLinearMaterial)
            ):
                raise TypeError("Unknown link material.")
            if self.stiffness is not None or self.damping is not None:
                raise ValueError(
                    "Links with material do not store generalized stiffness/damping matrices. "
                    "Update link.material and rebuild the model with with_params(). "
                    "For a fixed-basis link defined by generalized matrices, "
                    "provide stiffness and damping with material=None."
                )
            self.material.validate_structure()
        elif self.stiffness is None or self.damping is None:
            raise ValueError(
                "Provide link.material, or both stiffness and damping for a fixed-basis link."
            )
        self._as_batch().validate_structure()
        if self.reference_strain.shape != (6,):
            raise ValueError("reference_strain must have shape (6,).")

    def validate_values(self) -> None:
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        self._as_batch().validate_values()
        if self.material is not None:
            self.material.validate_values()


class GVSSegmentParams(BaseSystemParams):
    """One segment's canonical parameters in physical chain order."""

    joint: GVSJointParams
    link: GVSLinkParams
    strain_parameterization: StrainParameterization

    def __check_init__(self) -> None:
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        self.validate_for_update()

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        if not isinstance(self.joint, GVSJointParams) or not isinstance(
            self.link, GVSLinkParams
        ):
            raise TypeError(
                "segment joint and link must be GVSJointParams and GVSLinkParams."
            )
        if not isinstance(self.strain_parameterization, StrainParameterization):
            raise TypeError("strain_parameterization must be a StrainParameterization.")
        self.joint.validate_structure()
        self.link.validate_structure()
        n = self.strain_parameterization.num_coordinates
        names = self.strain_parameterization.coordinate_names
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("num_coordinates must be a nonnegative static integer.")
        if (
            len(names) != n
            or len(set(names)) != n
            or any(not isinstance(name, str) for name in names)
        ):
            raise ValueError(
                "coordinate_names must contain one unique name per coordinate."
            )
        parameterization_layout(self.strain_parameterization)
        if self.link.stiffness is not None and self.link.stiffness.shape != (n, n):
            raise ValueError(f"link matrices must have shape ({n}, {n}).")

    def validate_values(self) -> None:
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        self.joint.validate_values()
        self.link.validate_values()


class GVSParams(BaseSoftRobotParams):
    """Canonical GVS parameters grouped by segment.

    Use ``segments[i].link`` and ``segments[i].strain_parameterization`` for
    updates and differentiation. ``link`` and ``joint`` are computed, batched
    compatibility views in canonical strain-component order. They are not
    PyTree leaves. Execution packing occurs at construction/update boundaries.
    """

    is_planar: ClassVar[bool] = False
    segments: tuple[GVSSegmentParams, ...]
    _max_dof: int | None = eqx.field(static=True, default=None, kw_only=True)

    def __check_init__(self) -> None:
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        object.__setattr__(self, "segments", tuple(self.segments))
        self.validate_for_update()

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        if not self.segments:
            raise ValueError("GVS requires at least one segment.")
        for segment in self.segments:
            if not isinstance(segment, GVSSegmentParams):
                raise TypeError("segments must contain GVSSegmentParams.")
            segment.validate_structure()
        if jnp.asarray(self.gravity).shape != (3,):
            raise ValueError("gravity must have shape (3,).")

    def validate_values(self) -> None:
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        for segment in self.segments:
            segment.validate_values()

    def validate_structure_compatibility(self, structure: GVSStructure) -> None:
        """Evaluate validate structure compatibility.

        Args:
            structure: Static model structure against which the parameters are resolved
                or validated.

        Returns:
            None. Raises an exception if parameters change the static model layout.
        """
        if len(self.segments) != len(structure.segments):
            raise ValueError("params must contain one entry per segment.")

        for segment, layout in zip(self.segments, structure.segments, strict=True):
            field = segment.strain_parameterization
            if (
                type(field) is not FixedBasisStrainParameterization
                and segment.link.material is None
            ):
                raise ValueError(
                    "Configuration-dependent strain mechanics requires link.material "
                    "(IsotropicMaterial or SectionalLinearMaterial). Constant generalized "
                    "stiffness/damping matrices are supported for fixed-basis links. "
                    "CoordinateImpedance is optional for an additional coordinate "
                    "spring/damper; it does not replace link.material."
                )
            if (
                layout.parameterization_layout is not None
                and parameterization_layout(field) != layout.parameterization_layout
            ):
                raise ValueError(
                    "Changing the strain parameterization layout requires reconstruction."
                )
            if layout.basis is not None and (
                type(field) is not FixedBasisStrainParameterization
                or (field.family, field.strain_selector, field.basis_order)
                != (
                    layout.basis.type,
                    layout.basis.strain_selector,
                    layout.basis.basis_order,
                )
            ):
                raise ValueError(
                    "Changing the strain parameterization requires reconstruction."
                )
            if field.num_coordinates != layout.link_dof:
                raise ValueError(
                    "Changing the coordinate count requires reconstruction."
                )
            n = Joint.DICT_JOINT_TYPE_DOF[layout.joint.type]
            if segment.joint.stiffness.shape != (n, n):
                raise ValueError(f"joint matrices must have shape ({n}, {n}).")
            count = sum(layout.link.cross_section_profile_parameter_counts)
            if segment.link.cross_section_coefficients.shape != (count,):
                raise ValueError(
                    f"cross_section_coefficients must have shape ({count},)."
                )
        self._pack(structure).validate_structure_compatibility(structure)

    def validate_value_compatibility(self, structure: GVSStructure) -> None:
        """Evaluate validate value compatibility.

        Args:
            structure: Static model structure against which the parameters are resolved
                or validated.

        Returns:
            None. Raises an exception if physical values are incompatible with the model
            structure.
        """
        self._pack(structure).validate_value_compatibility(structure)
        for segment, layout in zip(self.segments, structure.segments, strict=True):
            material = segment.link.material
            law = layout.link.constitutive_law
            geometry = layout.link.cross_section_geometry
            if isinstance(material, IsotropicMaterial) and law.requires_poisson_ratio(
                geometry
            ):
                law.validate_poisson_ratio(
                    geometry,
                    material.young_modulus / (2 * material._resolved_shear_modulus())
                    - 1,
                )

    def _pack(self, structure: GVSStructure | None = None) -> _PackedGVSParams:
        """Build the derived batched layout using differentiable array operations.

        Args:
            structure: Static model structure against which the parameters are resolved
                or validated.

        Returns:
            Derived padded parameters in execution order; canonical segment parameters
            remain authoritative.
        """
        required = max(
            max(s.joint.stiffness.shape[0], s.strain_parameterization.num_coordinates)
            for s in self.segments
        )
        width = self._max_dof if self._max_dof is not None else required
        if structure is not None and structure.max_dof is not None:
            width = structure.max_dof
        if width < required:
            raise ValueError("max_dof is smaller than the required coordinate count.")

        material_matrices = {}
        for index, segment in enumerate(self.segments):
            if segment.link.material is not None:
                if structure is None:
                    raise ValueError(
                        "Material-backed parameters require structure; use params.segments[i].link."
                    )

                material_matrices[index] = projected_matrices(
                    segment,
                    structure.segments[index],
                    structure.scale_rotational_basis_by_length,
                )

        def matrices(owner: str, name: str) -> Array:
            """Stacked, permuted, and padded matrices for the requested component field.

            Args:
                owner: Component owner, either ``"link"`` or ``"joint"``.
                name: Parameter field name.

            Returns:
                Stacked, permuted, and padded matrices for the requested component
                field.
            """
            result = []
            for index, segment in enumerate(self.segments):
                matrix = (
                    material_matrices[index][0 if name == "stiffness" else 1]
                    if owner == "link" and index in material_matrices
                    else getattr(getattr(segment, owner), name)
                )
                if owner == "link":
                    field = segment.strain_parameterization
                    order = coordinate_order(field)
                    if order != tuple(range(field.num_coordinates)):
                        inverse = jnp.asarray(np.argsort(order), dtype=jnp.int32)
                        matrix = matrix[inverse[:, None], inverse[None, :]]
                padding = width - matrix.shape[0]
                result.append(jnp.pad(matrix, ((0, padding), (0, padding))))
            return jnp.stack(result)

        links = tuple(s.link for s in self.segments)
        coefficient_count = max(link.cross_section_coefficients.size for link in links)

        def optional_inertias(name: str) -> Array | None:
            """Stacked optional inertias with zero placeholders, or None if absent
            everywhere.

            Args:
                name: Parameter field name.

            Returns:
                Stacked optional inertias with zero placeholders, or None if absent
                everywhere.
            """
            values = [getattr(link, name) for link in links]
            present = [value for value in values if value is not None]
            if not present:
                return None
            # Constant inertias may broadcast to an existing quadrature layout.
            shape = max((value.shape for value in present), key=len)
            return jnp.stack(
                [
                    jnp.zeros(shape, dtype=present[0].dtype)
                    if value is None
                    else jnp.broadcast_to(value, shape)
                    for value in values
                ]
            )

        sectional = optional_inertias("sectional_inertia")
        mask = (
            None
            if sectional is None
            else jnp.asarray(
                [
                    False
                    if link.sectional_inertia is None
                    else True
                    if link.sectional_inertia_mask is None
                    else link.sectional_inertia_mask
                    for link in links
                ],
                dtype=bool,
            )
        )
        return _PackedGVSParams(
            gravity=self.gravity,
            joint=JointParams(
                matrices("joint", "stiffness"), matrices("joint", "damping")
            ),
            link=ContinuumLinkParams(
                length=jnp.stack([link.length for link in links]),
                density=jnp.stack([link.density for link in links]),
                reference_strain=jnp.stack([link.reference_strain for link in links]),
                cross_section=CrossSectionParams(
                    jnp.stack(
                        [
                            jnp.pad(
                                link.cross_section_coefficients,
                                (
                                    0,
                                    coefficient_count
                                    - link.cross_section_coefficients.size,
                                ),
                            )
                            for link in links
                        ]
                    )
                ),
                stiffness=matrices("link", "stiffness"),
                damping=matrices("link", "damping"),
                sectional_inertia=sectional,
                sectional_inertia_mask=mask,
                tip_inertia=optional_inertias("tip_inertia"),
            ),
        )

    @classmethod
    def _from_packed(
        cls,
        packed: _PackedGVSParams,
        parameterizations: tuple[StrainParameterization, ...],
        joint_dofs: tuple[int, ...],
        coefficient_counts: tuple[int, ...],
    ) -> GVSParams:
        """Segment-grouped parameters reconstructed from the compatibility representation.

        Args:
            packed: Derived batched link and joint parameters in execution order.
            parameterizations: Child strain parameterizations, concatenated in the
                supplied coordinate order.
            joint_dofs: Active joint coordinate count for each segment.
            coefficient_counts: Number of active section-profile coefficients per link.

        Returns:
            Segment-grouped parameters reconstructed from the compatibility
            representation.
        """
        segments = []
        for i, (field, joint_dof, count) in enumerate(
            zip(parameterizations, joint_dofs, coefficient_counts, strict=True)
        ):
            columns = jnp.asarray(coordinate_order(field), dtype=jnp.int32)
            link = packed.link
            segments.append(
                GVSSegmentParams(
                    joint=GVSJointParams(
                        packed.joint.stiffness[i, :joint_dof, :joint_dof],
                        packed.joint.damping[i, :joint_dof, :joint_dof],
                    ),
                    link=GVSLinkParams(
                        length=link.length[i],
                        density=link.density[i],
                        reference_strain=link.reference_strain[i],
                        cross_section_coefficients=link.cross_section.coefficients[
                            i, :count
                        ],
                        stiffness=link.stiffness[i][columns[:, None], columns[None, :]],
                        damping=link.damping[i][columns[:, None], columns[None, :]],
                        **{
                            name: None
                            if getattr(link, name) is None
                            else getattr(link, name)[i]
                            for name in (
                                "sectional_inertia",
                                "sectional_inertia_mask",
                                "tip_inertia",
                            )
                        },
                    ),
                    strain_parameterization=field,
                )
            )
        return cls(
            segments=tuple(segments),
            gravity=packed.gravity,
            _max_dof=packed.link.stiffness.shape[-1],
        )

    @property
    def link(self) -> ContinuumLinkParams:
        """Computed compatibility view; prefer ``segments[i].link``.

        Returns:
            Derived batched link parameters; updates should target the canonical
            segments.
        """
        return self._pack().link

    @property
    def joint(self) -> JointParams:
        """Computed compatibility view; prefer ``segments[i].joint``.

        Returns:
            Derived batched joint parameters in execution order.
        """
        return self._pack().joint

    def replace(self, **updates: object) -> GVSParams:
        """Replace grouped parameters, or adapt legacy batched link/joint updates.

        Args:
            updates: Named replacements for the selected parameter component.

        Returns:
            Validated parameter copy containing the requested replacements.
        """
        if not ({"link", "joint"} & updates.keys()):
            return super().replace(**updates)
        if "segments" in updates:
            raise ValueError("Replace segments or batched link/joint views, not both.")
        packed = self._pack().replace(**updates)
        return self._from_packed(
            packed,
            tuple(s.strain_parameterization for s in self.segments),
            tuple(s.joint.stiffness.shape[0] for s in self.segments),
            tuple(s.link.cross_section_coefficients.size for s in self.segments),
        )


def _as_strong_array(value: object) -> Array:
    """Keep dtype while removing weak typing that could retrace numeric updates."""
    array = jnp.asarray(value)
    return jnp.asarray(array, dtype=array.dtype)


class HelicoidalBackboneParams(BaseSystemParams):
    """Endpoint sectional stiffnesses for one segment in its backbone material frame.

    The coefficients describe the equivalent rod's effective lattice response.
    Local x is longitudinal and y/z are transverse, with component order
    ``[twist, bend_y, bend_z, extension, shear_y, shear_z]``. Individual helical
    strands' properties must first be reduced to this backbone constitutive law.

    Compliance varies linearly over normalized reference backbone arc length
    ``u = s/L``, measured from the segment's proximal end:
    ``C(u) = (1-u)/stiffness_base + u/stiffness_tip``. The sectional stiffness
    is ``diag(1/C(u))``. Equal endpoint values give constant stiffness.
    All six endpoint entries must be finite and positive. Active strains are
    selected by the segment's strain basis.

    Pass this object to ``with_constitutive_params`` for Gauss projection.
    Reapplying it after a length change preserves the endpoint stiffnesses and
    stretches the profile over the new length. Numeric updates reuse compilation
    with fixed shapes and dtypes.

    Attributes:
        stiffness_base: Diagonal sectional stiffness at the segment's proximal
            end, shape ``(6,)``. Rotational entries have units N m²;
            translational entries have units N.
        stiffness_tip: Diagonal sectional stiffness at the segment's distal end,
            with the same shape, component order, frame, and units.
        damping_time_constant: Kelvin-Voigt time constant [s], either a scalar
            shared by all strains or shape ``(6,)`` in backbone material-frame
            order ``[twist, bend_y, bend_z, extension, shear_y, shear_z]``.
            Relates sectional viscous damping to sectional stiffness for each
            strain component: ``D_i(s) = tau_i * K_i(s)``. Sectional damping is
            projected onto the GVS basis using Gauss quadrature. Zero disables
            damping for that component.
        admissible_strains: Six static flags in native strain order. Active basis
            strains must be admissible. Helix conversion marks inadmissible shear
            entries false; their endpoint values are finite padding. Numeric
            replacements preserve these restrictions.
    """

    stiffness_base: Array
    stiffness_tip: Array
    damping_time_constant: Array
    admissible_strains: tuple[bool, ...] = eqx.field(static=True, default=(True,) * 6)

    def __check_init__(self) -> None:
        for name in ("stiffness_base", "stiffness_tip", "damping_time_constant"):
            object.__setattr__(self, name, _as_strong_array(getattr(self, name)))
        self.validate_for_update()

    def _normalize_replacement(self, name: str, value: object) -> object:
        if name == "admissible_strains":
            raise ValueError(
                "admissible_strains is fixed when constructing the parameters."
            )
        return _as_strong_array(value)

    @classmethod
    def from_compliance(
        cls,
        *,
        compliance: Array,
        compliance_gradient: Array,
        length: Array,
        damping_time_constant: Array,
        admissible_strains: tuple[bool, ...] = (True,) * 6,
    ) -> Self:
        """Convert an affine compliance law to endpoint stiffnesses.

        Evaluates ``C(s) = compliance + (L-s)*compliance_gradient`` at both
        ends. The supplied length is used for conversion; the returned
        object stores endpoint stiffnesses. Subsequent length changes preserve
        those values when the law is reprojected.

        Args:
            compliance: Distal backbone-frame compliance, shape ``(6,)``.
                Rotational entries have units 1/(N m²), translational entries 1/N.
            compliance_gradient: Compliance variation per unit reference distance
                from the distal end, shape ``(6,)``. Units are compliance
                units per metre, and ``dC/ds = -compliance_gradient``.
            length: Positive scalar reference backbone length [m].
            damping_time_constant: Effective backbone time constant [s], either
                a scalar or shape ``(6,)`` in native backbone strain order.
            admissible_strains: Static flags identifying admissible basis strains.

        Returns:
            Endpoint parameters reproducing the supplied law at this length.

        Raises:
            ValueError: If shapes are incompatible, length is invalid, compliance
                is not finite and positive throughout a link, or damping is invalid.
        """
        compliance = _as_strong_array(compliance)
        compliance_gradient = _as_strong_array(compliance_gradient)
        length = _as_strong_array(length)
        if compliance.shape != (6,):
            raise ValueError("compliance must have shape (6,).")
        if compliance_gradient.shape != compliance.shape:
            raise ValueError(
                "compliance_gradient must have the same shape as compliance."
            )
        if length.shape != ():
            raise ValueError("length must be scalar.")
        if not _contains_tracer((compliance, compliance_gradient, length)):
            with ensure_compile_time_eval():
                if not bool(jnp.all(jnp.isfinite(length) & (length > 0))):
                    raise ValueError("length must be finite and positive.")
                if not bool(jnp.all(jnp.isfinite(compliance_gradient))):
                    raise ValueError("compliance_gradient must be finite.")
                proximal = compliance + length * compliance_gradient
                if not bool(
                    jnp.all(
                        jnp.isfinite(compliance)
                        & (compliance > 0)
                        & jnp.isfinite(proximal)
                        & (proximal > 0)
                    )
                ):
                    raise ValueError(
                        "Compliance must be finite and positive throughout each link."
                    )
        return cls(
            stiffness_base=1 / (compliance + length * compliance_gradient),
            stiffness_tip=1 / compliance,
            damping_time_constant=damping_time_constant,
            admissible_strains=admissible_strains,
        )

    def validate_structure(self) -> None:
        if self.stiffness_base.shape != (6,):
            raise ValueError("stiffness_base must have shape (6,).")
        if self.stiffness_tip.shape != self.stiffness_base.shape:
            raise ValueError(
                "stiffness_tip must have the same shape as stiffness_base."
            )
        if self.damping_time_constant.shape not in ((), (6,)):
            raise ValueError("damping_time_constant must be scalar or have shape (6,).")

        if (
            not isinstance(self.admissible_strains, tuple)
            or len(self.admissible_strains) != 6
            or any(type(flag) is not bool for flag in self.admissible_strains)
        ):
            raise ValueError("admissible_strains must be a tuple of six booleans.")

    def validate_values(self) -> None:
        """Check concrete endpoint stiffnesses and damping times.

        Returns:
            None. Rejects nonfinite values, nonpositive stiffness or negative
            damping time constants.
        """
        for name in ("stiffness_base", "stiffness_tip"):
            values = _as_eager_numpy(getattr(self, name))
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f"{name} must be finite and positive.")
        damping_time = _as_eager_numpy(self.damping_time_constant)
        if not np.all(np.isfinite(damping_time) & (damping_time >= 0)):
            raise ValueError("damping_time_constant must be finite and nonnegative.")


class HelicoidalHelixParams(BaseSystemParams):
    """Helix-domain material and geometry for one soft helicoidal segment.

    Two equally spaced winding families share a constant strand cross-section
    normal to each strand's tangent. The segment backbone is straight along local
    x in its printed reference configuration. Each strand frame has x along its
    tangent, y along the projected outward radial direction, and z completing a
    right-handed frame. All lengths are in metres and angles in radians.

    ``to_backbone()`` linearizes the unloaded lattice, solves six unit-load cases at
    the soft segment tip relative to its fixed base, then fits the reference
    toolkit's affine bending-compliance and constant torsion/extension law. Both
    compliance measurement points are the soft segment ends.
    This eager preparation step is independent of the runtime GVS strain basis.
    Recompute it after material or geometry updates; prepared matrices can be
    installed with compilation reuse when structure/shapes/dtypes stay fixed.
    Run the sparse reduction eagerly, outside JAX transformations.

    Attributes:
        length: Soft segment's reference backbone length [m].
        radius_base: Helix centreline radius at the base [m].
        radius_tip: Helix centreline radius at the tip [m]; linear taper in between.
        num_turns: Number of revolutions each strand makes around the backbone
            over ``length``. One turn is 2π radians; positive fractional values
            are supported. The two families wind in opposite directions.
        density: Strand material mass density [kg/m³]. Strand volumes are summed
            additively, neglecting overlap at fused crossings.
        young_modulus: Strand material Young's modulus [Pa].
        shear_modulus: Strand material shear modulus [Pa].
        strand_cross_section: Optional strand cross-section geometry retained by
            the shape constructors. Direct property-only construction leaves it unset.
        strand_constitutive_law: Static strand shear/torsion choices. Defaults
            use effective shear and Saint-Venant torsion, with Marshall for
            rectangles. Cowper shear uses Poisson ratio E/(2G)-1.
        strand_area_override: Optional calibrated material area [m²].
        strand_second_moments_override: Optional calibrated principal y/z area
            moments, shape ``(2,)`` [m⁴].
        strand_torsion_constant_override: Optional calibrated torsion constant [m⁴].
        strand_shear_factors_override: Optional calibrated y/z shear factors,
            shape ``(2,)``. All four overrides are required for property-only
            inputs. Overrides persist through material, geometry and law updates;
            replace an override with None to derive it from the section again.
        helices_per_direction: Positive number of strands in each winding family.
        phase: Base azimuth of the first negative-winding strand [rad].
        winding_family_phase_offset: Base azimuth of the first positive-winding
            strand relative to the first negative-winding strand [rad]. For
            example, π/6 separates the two families by 30° at the segment base.
        fusion_stiffness_multiplier: Dimensionless multiplier of the stiffness
            of fused strand crossings, computed from material moduli and a
            square contact patch of side sqrt(strand_area). Larger values
            make the connections stiffer; 1 uses the contact-patch estimate.
        tip_attachment_stiffness_multiplier: Stiffness of each strand's
            attachment to the tip ring relative to a fused crossing. The
            reference uses 10; strand bases are rigidly attached.
        damping_time_constant: Effective backbone Kelvin-Voigt time constant [s],
            either a scalar or shape ``(6,)`` ordered as
            ``[twist, bend_y, bend_z, extension, shear_y, shear_z]`` in the
            backbone material frame. Relates sectional viscous damping to fitted
            backbone sectional stiffness: ``D_i(s) = tau_i * K_i(s)``. Passed
            through the helix reduction unchanged; sectional damping is then
            projected onto the GVS basis using Gauss quadrature.

    References:
        CharlesQueen (2026). helicoid-toolkit, spec/identify.py,
        lattice/assembly2.py and rod/equiv_rod.py, revision 76c659d.
        https://github.com/CharlesQueen/helicoid-toolkit

        Qin et al. (2026). Cosserat Modeling of Trimmed Helicoid Soft Arms
        with a Separated-Section Constitutive Law. arXiv:2609.25264.
        https://arxiv.org/abs/2609.25264
    """

    length: Array
    radius_base: Array
    radius_tip: Array
    num_turns: Array
    density: Array
    young_modulus: Array
    shear_modulus: Array
    strand_area_override: Array | None = None
    strand_second_moments_override: Array | None = None
    strand_torsion_constant_override: Array | None = None
    strand_shear_factors_override: Array | None = None
    strand_constitutive_law: RodConstitutiveLaw = eqx.field(
        static=True,
        default=RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.EFFECTIVE_AREA,
            torsion=TorsionRodModel.SAINT_VENANT,
        ),
    )
    helices_per_direction: int = eqx.field(static=True, default=3)
    phase: Array = 0.0
    winding_family_phase_offset: Array = np.pi / 6
    fusion_stiffness_multiplier: Array = 4.0
    tip_attachment_stiffness_multiplier: Array = 10.0
    damping_time_constant: Array = 0.0
    strand_cross_section: StrandCrossSection | None = None

    def __check_init__(self) -> None:
        for name in HelicoidalHelixParams.__annotations__:
            if (
                name
                not in {
                    "helices_per_direction",
                    "strand_cross_section",
                    "strand_constitutive_law",
                }
                and getattr(self, name) is not None
            ):
                object.__setattr__(self, name, _as_strong_array(getattr(self, name)))
        self.validate_for_update()

    def replace(self, **updates: object) -> Self:
        """Replace geometry, material, static law or calibration fields together.

        Args:
            **updates: Parameter fields to replace. Set an override to ``None``
                to derive that property from geometry and the strand law again.

        Returns:
            A validated helix parameter object with the requested changes.
        """
        unknown = set(updates) - {field.name for field in fields(self)}
        if unknown:
            raise KeyError(f"Unknown parameter field(s): {', '.join(sorted(unknown))}")
        return replace(self, **updates)

    @classmethod
    def from_cross_section(
        cls, strand_cross_section: StrandCrossSection, **kwargs
    ) -> Self:
        """Derive mechanical properties and retain geometry for visualization.

        Geometry, material and the strand law determine the current properties.
        Optional ``strand_*_override`` keywords supply calibrated properties.
        Other keywords specify lattice geometry, material and fusion.
        """
        if not isinstance(strand_cross_section, StrandCrossSection):
            raise TypeError("strand_cross_section must be a StrandCrossSection.")
        strand_cross_section.validate_for_update()
        return cls(strand_cross_section=strand_cross_section, **kwargs)

    @classmethod
    def circular(cls, *, strand_radius: float, **kwargs) -> Self:
        """Construct solid circular strands, retaining their radius [m]."""
        return cls.from_cross_section(
            StrandCrossSection.circular(strand_radius), **kwargs
        )

    @classmethod
    def circular_hollow(
        cls, *, strand_radius: float, wall_thickness: float, **kwargs
    ) -> Self:
        """Construct circular tubes from outer radius and wall thickness [m]."""
        return cls.from_cross_section(
            StrandCrossSection.circular_hollow(
                radius=strand_radius, wall_thickness=wall_thickness
            ),
            **kwargs,
        )

    @classmethod
    def rectangular(cls, *, width: float, height: float, **kwargs) -> Self:
        """Construct solid rectangular strands with height along y, width along z [m]."""
        return cls.from_cross_section(
            StrandCrossSection.rectangular(width=width, height=height), **kwargs
        )

    @classmethod
    def rectangular_hollow(
        cls, *, width: float, height: float, wall_thickness: float, **kwargs
    ) -> Self:
        """Construct hollow rectangular strands with height along y, width along z.

        Dimensions are in metres. The default strand law uses Marshall torsion
        and Jourawski effective shear areas. Calibration overrides can supply
        individual sectional properties.
        """
        return cls.from_cross_section(
            StrandCrossSection.rectangular_hollow(
                width=width, height=height, wall_thickness=wall_thickness
            ),
            **kwargs,
        )

    @property
    def strand_cross_section_properties(self) -> RodCrossSectionProperties:
        """Resolve current geometry, material and law, then apply calibration overrides.

        Derived quantities follow parameter updates without caching. Calibrated
        shear factors multiply the resolved material area to give effective areas.
        """
        if self.strand_cross_section is None:
            area = self.strand_area_override
            return RodCrossSectionProperties(
                area,
                self.strand_second_moments_override,
                self.strand_torsion_constant_override,
                area * self.strand_shear_factors_override,
            )
        section = self.strand_cross_section
        derived = self.strand_constitutive_law.cross_section_properties(
            section.geometry,
            section.outer_dimensions,
            section.inner_dimensions,
            poisson_ratio=self.young_modulus / (2 * self.shear_modulus) - 1,
            shear_factors_override=self.strand_shear_factors_override,
        )
        area = (
            derived.area
            if self.strand_area_override is None
            else self.strand_area_override
        )
        moments = (
            derived.second_moments
            if self.strand_second_moments_override is None
            else self.strand_second_moments_override
        )
        torsion = (
            derived.torsion_constant
            if self.strand_torsion_constant_override is None
            else self.strand_torsion_constant_override
        )
        return RodCrossSectionProperties(
            area, moments, torsion, area * derived.shear_factors
        )

    @property
    def strand_area(self) -> Array:
        """Resolved strand material area [m²]."""
        return self.strand_cross_section_properties.area

    @property
    def strand_second_moments(self) -> Array:
        """Resolved principal y/z area moments [m⁴]."""
        return self.strand_cross_section_properties.second_moments

    @property
    def strand_torsion_constant(self) -> Array:
        """Resolved torsion constant [m⁴]."""
        return self.strand_cross_section_properties.torsion_constant

    @property
    def strand_shear_factors(self) -> Array:
        """Resolved y/z effective-area fractions."""
        return self.strand_cross_section_properties.shear_factors

    def validate_structure(self) -> None:
        if not isinstance(self.strand_constitutive_law, RodConstitutiveLaw):
            raise TypeError("strand_constitutive_law must be a RodConstitutiveLaw.")
        if self.strand_cross_section is not None:
            if not isinstance(self.strand_cross_section, StrandCrossSection):
                raise TypeError(
                    "strand_cross_section must be a StrandCrossSection or None."
                )
            self.strand_cross_section.validate_structure()
            self.strand_constitutive_law.validate_geometry(
                self.strand_cross_section.geometry,
                self.strand_cross_section.wall_thickness is not None,
            )
        elif any(
            getattr(self, name) is None
            for name in (
                "strand_area_override",
                "strand_second_moments_override",
                "strand_torsion_constant_override",
                "strand_shear_factors_override",
            )
        ):
            raise ValueError(
                "Property-only helix inputs require all four strand overrides."
            )
        if (
            isinstance(self.helices_per_direction, bool)
            or not isinstance(self.helices_per_direction, int)
            or self.helices_per_direction < 1
        ):
            raise ValueError("helices_per_direction must be a positive integer.")
        for name in HelicoidalHelixParams.__annotations__:
            if name in {
                "helices_per_direction",
                "strand_cross_section",
                "strand_constitutive_law",
            }:
                continue
            if getattr(self, name) is None:
                if name.endswith("_override"):
                    continue
                raise ValueError(f"{name} must not be None.")
            if name == "damping_time_constant":
                if self.damping_time_constant.shape not in ((), (6,)):
                    raise ValueError(
                        "damping_time_constant must be scalar or have shape (6,)."
                    )
                continue
            shape = (
                (2,)
                if name
                in {"strand_second_moments_override", "strand_shear_factors_override"}
                else ()
            )
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}.")

        _ = self.strand_cross_section_properties

    def validate_values(self) -> None:
        if self.strand_cross_section is not None:
            self.strand_cross_section.validate_values()
        for name in HelicoidalHelixParams.__annotations__:
            if (
                name
                in {
                    "helices_per_direction",
                    "strand_cross_section",
                    "strand_constitutive_law",
                }
                or getattr(self, name) is None
            ):
                continue
            values = np.asarray(getattr(self, name))
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite.")
            if name in {"phase", "winding_family_phase_offset"}:
                continue
            if name == "damping_time_constant":
                valid = (values >= 0).all()
            else:
                valid = (values > 0).all()
            if not valid:
                raise ValueError(
                    f"{name} must be {'nonnegative' if name == 'damping_time_constant' else 'positive'}."
                )

    def sectional_inertia(self, s: Array) -> Array:
        """Evaluate strand inertia per reference backbone length at positions ``s``.

        Sum strand-normal section inertias after rotating into the backbone
        frame and shifting to its centreline. The arc-length factor converts
        strand length to backbone length. Each section moves with its backbone
        material frame. Strand volumes are additive at crossings.

        Args:
            s: Reference backbone arc positions [m], scalar or array, in [0, length].

        Returns:
            Angular-first spatial inertia, shape ``(*s.shape, 6, 6)``. Rotational,
            coupling and translational blocks have units kg m, kg and kg/m.
            Supports JAX differentiation and compilation.
        """
        self.validate_for_update()
        s = jnp.asarray(s)
        slope = (self.radius_tip - self.radius_base) / self.length
        radius = self.radius_base + slope * s
        angles = (
            self.phase
            + 2
            * jnp.pi
            * jnp.arange(self.helices_per_direction)
            / self.helices_per_direction
        )
        phases = jnp.concatenate((angles, angles + self.winding_family_phase_offset))
        rates = (
            2
            * jnp.pi
            * self.num_turns
            / self.length
            * jnp.repeat(jnp.array([-1.0, 1.0]), self.helices_per_direction)
        )
        theta = phases + s[..., None] * rates
        cosine, sine = jnp.cos(theta), jnp.sin(theta)
        zero, one = jnp.zeros_like(theta), jnp.ones_like(theta)
        radius = radius[..., None]
        radial = jnp.stack((zero, cosine, sine), axis=-1)
        tangent = jnp.stack(
            (
                one,
                slope * cosine - radius * rates * sine,
                slope * sine + radius * rates * cosine,
            ),
            axis=-1,
        )
        arc_factor = jnp.linalg.norm(tangent, axis=-1)
        tangent = tangent / arc_factor[..., None]
        normal = radial - jnp.sum(radial * tangent, axis=-1, keepdims=True) * tangent
        normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
        frame = jnp.stack((tangent, normal, jnp.cross(tangent, normal)), axis=-1)
        properties = self.strand_cross_section_properties
        iy, iz = properties.second_moments
        # Polar area moment Iy+Iz determines mass inertia; Saint-Venant's
        # torsion constant describes elasticity and can differ for noncircles.
        section = jnp.diag(jnp.stack((iy + iz, iy, iz)))
        inertia = (
            self.density
            * arc_factor[..., None, None]
            * (frame @ section @ jnp.swapaxes(frame, -1, -2))
        )
        mass = self.density * properties.area * arc_factor
        center = radius[..., None] * radial
        return jnp.sum(spatial_inertia(mass, center, inertia), axis=-3)

    def to_backbone(self) -> HelicoidalBackboneParams:
        """Fit endpoint stiffnesses and admissible strains for this segment.

        Run eagerly on the CPU after material or geometry updates. The returned
        ``admissible_strains`` identifies which strains the fitted law supports;
        use it when choosing the segment's strain basis. Inadmissible residual
        shear constrains both shear strains. An inadmissible bending, torsion,
        or extension fit raises ``ValueError``.
        Returns:
            Reduced backbone material parameters fitted to the reference helix.

        """

        return _helicoidal_reduction.reduce_helix(self).backbone

    def reduction_diagnostics(self) -> dict[str, Array | float]:
        """Run the reduction and return diagnostics for inspecting the fit.

        Returns:
            A dictionary containing ``tip_compliance``, the symmetric 6×6
            compliance at the soft tip relative to its fixed base, in native
            ``[rotation_x/y/z, translation_x/y/z]`` order. Columns correspond
            to tip moments/forces; block units are 1/(N m), 1/N and m/N.
            ``shear_compliance_residual`` is the mean transverse tip compliance
            after subtracting fitted bending [m/N]; values <= 1e-9 constrain
            shear. ``relative_asymmetry`` is the relative antisymmetric norm
            before symmetrization, measuring numerical solve accuracy.
        """

        result = _helicoidal_reduction.reduce_helix(self)
        return {
            "tip_compliance": result.tip_compliance,
            "shear_compliance_residual": result.shear_compliance_residual,
            "relative_asymmetry": result.relative_asymmetry,
        }
