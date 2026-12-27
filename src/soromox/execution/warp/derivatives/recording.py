"""Scalar recording for differentiating serial mechanics without taping scratch writes.

The graph depends only on topology. Each Warp world evaluates its own coefficients
and retains two local partials per instruction for repeated products.
"""

from __future__ import annotations

import numpy as np

INPUT, CONSTANT, ADD, MUL, INV, SIN, COS, ROOT, POSITIVE, STEP = range(10)


class Graph:
    """Intern scalar operations and eliminate structural zeros during binding."""

    def __init__(self):
        self.rows = []
        self.memo = {}
        self.input_width = 0

    def node(self, op, a=0, b=0, value=0.0):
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
            self.memo[key] = Scalar(self, len(self.rows))
            self.rows.append(key)
        return self.memo[key]

    def scalar(self, x):
        return x if isinstance(x, Scalar) else self.node(CONSTANT, value=x)

    def input(self, array):
        """Reserve a contiguous block of per-world input operands.

        Args:
            array: Native array with a leading world dimension.

        Returns:
            Symbolic row retaining the trailing shape.
        """
        offset = self.input_width
        self.input_width += int(np.prod(array.shape[1:]))
        return np.array(
            [
                self.node(INPUT, value=offset + i)
                for i in range(int(np.prod(array.shape[1:])))
            ],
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

    def direction(self, outputs, variables, tangent):
        """Differentiate a kinematic expression before device replay.

        Args:
            outputs: Symbolic pose or velocity matrix.
            variables: Independent local configuration coordinates.
            tangent: One configuration perturbation.

        Returns:
            Directional derivative as a new expression.
        """
        cache = {x.i: t for x, t in zip(variables, tangent, strict=True)}

        def visit(i):
            if i in cache:
                return cache[i]
            op, a, b, _ = self.rows[i]
            x, y = Scalar(self, a), Scalar(self, b)
            if op in (INPUT, CONSTANT, STEP):
                result = 0.0
            elif op == ADD:
                result = visit(a) + visit(b)
            elif op == MUL:
                result = x * visit(b) + y * visit(a)
            else:
                derivative = {
                    INV: lambda: -(Scalar(self, i) ** 2),
                    SIN: lambda: cos(x),
                    COS: lambda: -sin(x),
                    ROOT: lambda: 0.5 / Scalar(self, i),
                    POSITIVE: lambda: self.node(STEP, a),
                }[op]()
                result = derivative * visit(a)
            cache[i] = result
            return result

        return np.vectorize(
            lambda x: visit(x.i) if isinstance(x, Scalar) else 0.0, otypes=[object]
        )(outputs)


class Scalar:
    """Index of a dynamic quantity in a Warp recording."""

    __slots__ = ("graph", "i")

    def __init__(self, graph, i):
        self.graph = graph
        self.i = i

    def __add__(self, other):
        if isinstance(other, np.ndarray):
            return NotImplemented
        if other == 0:
            return self
        return self.graph.node(ADD, self.i, self.graph.scalar(other).i)

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, np.ndarray):
            return NotImplemented
        if other == 0:
            return 0.0
        if other == 1:
            return self
        return self.graph.node(MUL, self.i, self.graph.scalar(other).i)

    __rmul__ = __mul__

    def __neg__(self):
        return self * (-1.0)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        return self * (1.0 / other)

    def __rtruediv__(self, other):
        return other * self.graph.node(INV, self.i)

    def __pow__(self, n):
        if n == 0:
            return 1.0
        return self * (self ** (n - 1))


def positive(x):
    return x.graph.node(POSITIVE, x.i) if isinstance(x, Scalar) else max(x, 0.0)


def sin(x):
    return x.graph.node(SIN, x.i) if isinstance(x, Scalar) else np.sin(x)


def cos(x):
    return x.graph.node(COS, x.i) if isinstance(x, Scalar) else np.cos(x)


def sqrt(x):
    return x.graph.node(ROOT, x.i) if isinstance(x, Scalar) else np.sqrt(x)
