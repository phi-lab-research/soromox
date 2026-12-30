"""Build scalar expressions on the host for reuse across Warp worlds.

The graph stores topology and literals. Device buffers and differentiation
policies belong to the operation that evaluates the expressions.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import NotImplementedType
from typing import Protocol

import numpy as np

INPUT, CONSTANT, ADD, MUL, INV, SIN, COS, ROOT, POSITIVE, STEP = range(10)


class ArrayShape(Protocol):
    """Shape of a native input without reading its data on the host."""

    shape: tuple[int, ...]
    """World count followed by the per-world dimensions."""


class ExpressionGraph:
    """Intern scalar operations and eliminate structural zeros during binding."""

    def __init__(self) -> None:
        """Initialize an empty graph.

        Returns:
            None. New inputs start at column zero.
        """
        self.invalid_derivative: Scalar = 0.0
        self.rows = []
        self.memo = {}
        self.input_width = 0
        self.samples: list[np.ndarray] = []

    def sample(self, values: np.ndarray) -> np.ndarray:
        """Keep common samples literal and pack varying rows as inactive inputs.

        Args:
            values: Material coordinates or basis weights in world order.

        Returns:
            A row of literals or symbols with the sample axes preserved.
        """
        if np.all(values == values[:1]):
            return values[0]
        self.samples.append(values.reshape(len(values), -1))
        return self.input(values)

    def node(
        self, op: int, a: int = 0, b: int = 0, value: float = 0.0
    ) -> ScalarExpression:
        """Register one scalar expression.

        Args:
            op: Operation identifier.
            a: Left input index.
            b: Right input index.
            value: Literal or input column.

        Returns:
            Result node.
        """
        key = (op, a, b, float(value))
        if key not in self.memo:
            self.memo[key] = ScalarExpression(self, len(self.rows))
            self.rows.append(key)
        return self.memo[key]

    def scalar(self, x: Scalar) -> ScalarExpression:
        """Promote a literal to an expression owned by this graph.

        Args:
            x: Numeric value or existing expression.

        Returns:
            A reference to the scalar node.

        Raises:
            ValueError: If the expression belongs to another graph.
        """
        if isinstance(x, ScalarExpression) and x.graph is not self:
            raise ValueError("Cannot combine expressions from different graphs")
        return x if isinstance(x, ScalarExpression) else self.node(CONSTANT, value=x)

    def input(self, array: ArrayShape) -> np.ndarray:
        """Reserve a contiguous block of per-world input operands.

        Args:
            array: Native array with a leading world dimension.

        Returns:
            Symbolic row retaining the trailing shape.
        """
        offset = self.input_width
        width = int(np.prod(array.shape[1:]))
        self.input_width += width
        return np.array(
            [self.node(INPUT, value=offset + i) for i in range(width)],
            object,
        ).reshape(array.shape[1:])

    def compact(self, roots: list[int]) -> tuple[np.ndarray, dict[int, int]]:
        """Retain only instructions reachable from a requested result or seed.

        Args:
            roots: Original scalar indices of output and active input leaves.

        Returns:
            Topologically ordered instruction rows and the old to new slot map.
        """
        needed = set(roots)
        for i in reversed(range(len(self.rows))):
            if i not in needed:
                continue
            op, a, b, _ = self.rows[i]
            if op not in (INPUT, CONSTANT):
                needed.add(a)
            if op in (ADD, MUL):
                needed.add(b)
        slots = {old: new for new, old in enumerate(sorted(needed))}
        rows = np.empty((len(slots), 4), dtype=np.float64)
        for old, new in slots.items():
            op, a, b, literal = self.rows[old]
            rows[new] = (op, slots.get(a, 0), slots.get(b, 0), literal)
        return rows, slots

    def jvp(
        self,
        inputs: np.ndarray,
        outputs: Scalar | np.ndarray,
        *,
        tangent: Sequence[Scalar] | np.ndarray,
    ) -> np.ndarray:
        """Form a directional derivative of scalar or array expressions.

        Args:
            inputs: Independent scalar expressions.
            outputs: Scalar or array of expressions to differentiate.
            tangent: One perturbation per input.

        Returns:
            An array with the shape of outputs, including shape () for a scalar.

        Raises:
            ValueError: If an input belongs to another graph or the tangent
                length differs from the input count.
        """
        if any(x.graph is not self for x in inputs):
            raise ValueError("Inputs must belong to this graph")
        cache = {x.index: t for x, t in zip(inputs, tangent, strict=True)}

        def operand(index: int) -> Scalar:
            """Read an operand while keeping constants numeric.

            Args:
                index: Source instruction index.

            Returns:
                Literal value or expression reference.
            """
            op, _, _, literal = self.rows[index]
            return literal if op == CONSTANT else ScalarExpression(self, index)

        def visit(i: int) -> Scalar:
            """Differentiate a node once and reuse its tangent.

            Args:
                i: Instruction index.

            Returns:
                Scalar tangent of this instruction.
            """
            if i in cache:
                return cache[i]
            op, a, b, _ = self.rows[i]
            if op in (INPUT, CONSTANT, STEP):
                result = 0.0
            elif op == ADD:
                result = visit(a) + visit(b)
            elif op == MUL:
                result = operand(a) * visit(b) + operand(b) * visit(a)
            else:
                derivative = {
                    INV: lambda: -(ScalarExpression(self, i) ** 2),
                    SIN: lambda: self.node(COS, a),
                    COS: lambda: -self.node(SIN, a),
                    ROOT: lambda: 0.5 / ScalarExpression(self, i),
                    POSITIVE: lambda: self.node(STEP, a),
                }[op]()
                result = derivative * visit(a)
            cache[i] = result
            return result

        return np.vectorize(
            lambda x: (
                visit(self.scalar(x).index) if isinstance(x, ScalarExpression) else 0.0
            ),
            otypes=[object],
        )(outputs)


class ScalarExpression:
    """Reference to a scalar expression in a graph.

    Attributes:
        graph: Graph that owns the expression.
        index: Position in the graph's ordered instruction list.
    """

    __slots__ = ("graph", "index")

    def __init__(self, graph: ExpressionGraph, index: int) -> None:
        """Bind a scalar to an existing graph entry.

        Args:
            graph: Owner of the instruction.
            index: Position of the instruction.

        Returns:
            None. Store the reference without adding a new instruction.
        """
        self.graph = graph
        self.index = index

    def __add__(self, other: Scalar | np.ndarray) -> Scalar | NotImplementedType:
        """Add an operand.

        Args:
            other: Right operand.

        Returns:
            Sum or an array dispatch request.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        if other == 0:
            return self
        return self.graph.node(ADD, self.index, self.graph.scalar(other).index)

    __radd__ = __add__

    def __mul__(self, other: Scalar | np.ndarray) -> Scalar | NotImplementedType:
        """Multiply by an operand.

        Args:
            other: Right operand.

        Returns:
            Product or an array dispatch request.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        if other == 0:
            return 0.0
        if other == 1:
            return self
        return self.graph.node(MUL, self.index, self.graph.scalar(other).index)

    __rmul__ = __mul__

    def __neg__(self) -> ScalarExpression:
        """Negate the current value.

        Returns:
            Expression for the additive inverse.
        """
        return self * (-1.0)

    def __sub__(self, other: Scalar) -> Scalar:
        """Subtract an operand.

        Args:
            other: Right operand.

        Returns:
            Difference in expression order.
        """
        return self + (-other)

    def __rsub__(self, other: Scalar) -> Scalar:
        """Subtract this expression from the left operand.

        Args:
            other: Left operand.

        Returns:
            Difference in reversed operand order.
        """
        return other + (-self)

    def __truediv__(self, other: Scalar) -> Scalar:
        """Divide by the right operand.

        Args:
            other: Right operand.

        Returns:
            Quotient in expression order.
        """
        return self * (1.0 / other)

    def __rtruediv__(self, other: Scalar) -> Scalar:
        """Divide the left operand by this expression.

        Args:
            other: Left operand.

        Returns:
            Quotient in reversed operand order.
        """
        return other * self.graph.node(INV, self.index)

    def __pow__(self, n: int) -> Scalar:
        """Raise this expression to a nonnegative integer power.

        Args:
            n: Exponent.

        Returns:
            Unit literal for zero, otherwise a product expression.

        Raises:
            ValueError: If the exponent is negative.
        """
        if n < 0:
            raise ValueError("Expected a nonnegative exponent")
        if n == 0:
            return 1.0
        return self * (self ** (n - 1))


Scalar = float | ScalarExpression
