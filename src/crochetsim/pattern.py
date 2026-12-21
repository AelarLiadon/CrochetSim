"""Pattern parsing and stitch graph construction."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum

import networkx as nx
import numpy as np

from ._errors import InvalidPatternError, PatternSyntaxError, UnsolvableGraphError

__all__ = [
    "Pattern",
    "Row",
    "RowError",
    "Stitch",
    "StitchGraph",
    "StitchKind",
    "ValidationReport",
]


class StitchKind(Enum):
    """The three stitch types, with their production and consumption counts."""

    SC = "sc"
    INC = "inc"
    DEC = "dec"

    def produces(self, repeat: int = 1) -> int:
        """Return the number of stitches created in the new row.

        Parameters:
        - repeat: Stitch size; ``inc2`` has repeat 2.

        Returns:
        - Number of new stitches.
        """
        if self is StitchKind.SC:
            return 1
        if self is StitchKind.DEC:
            return 1
        return repeat + 1

    def consumes(self, repeat: int = 1) -> int:
        """Return the number of stitches worked into in the row below.

        Parameters:
        - repeat: Stitch size; ``dec2`` has repeat 2.

        Returns:
        - Number of parent stitches consumed.
        """
        if self is StitchKind.SC:
            return 1
        if self is StitchKind.INC:
            return 1
        return repeat + 1

    @classmethod
    def parse(cls, token: str) -> tuple[StitchKind, int]:
        """Split a stitch token into ``(kind, repeat)``.

        Parameters:
        - token: Stitch token such as ``"inc2"``.

        Returns:
        - The stitch kind and its repeat count.
        """
        for kind in cls:
            if token.startswith(kind.value):
                rest = token[len(kind.value) :]
                if rest == "":
                    return kind, 1
                if rest.isdigit():
                    return kind, int(rest)
        raise PatternSyntaxError(f"unknown stitch token {token!r}")

    @classmethod
    def try_parse(cls, token: str) -> tuple[StitchKind | None, int | None]:
        """Like :meth:`parse` but returns ``(None, None)`` instead of raising.

        Parameters:
        - token: Stitch token such as ``"inc2"``.

        Returns:
        - The parsed pair, or ``(None, None)`` for an unknown token.
        """
        try:
            return cls.parse(token)
        except ValueError:
            return None, None


@dataclass(frozen=True)
class Stitch:
    """One stitch instruction, e.g. ``sc``, ``inc``, ``dec2``."""

    kind: StitchKind
    repeat: int = 1

    def produces(self) -> int:
        """Return the number of stitches this instruction creates."""
        return self.kind.produces(self.repeat)

    def consumes(self) -> int:
        """Return the number of parent stitches this instruction works into."""
        return self.kind.consumes(self.repeat)

    def to_token(self) -> str:
        """Render the instruction as pattern text, such as ``"inc2"``."""
        return self.kind.value if self.repeat == 1 else f"{self.kind.value}{self.repeat}"

    @classmethod
    def parse(cls, token: str) -> Stitch:
        """Parse one stitch token into a :class:`Stitch`.

        Parameters:
        - token: Stitch token such as ``"inc2"``.

        Returns:
        - The parsed stitch instruction.
        """
        kind, repeat = StitchKind.parse(token)
        return cls(kind, repeat)

    @classmethod
    def parse_many(cls, token: str) -> list[Stitch]:
        """Expand one text token into stitches.

        ``"2 inc"`` is two separate increases; ``"inc2"`` is one increase of size 2.

        Parameters:
        - token: One comma-separated stitch field.

        Returns:
        - The expanded stitch instructions.
        """
        token = token.strip()
        if not token:
            return []
        if token.isnumeric():
            return [cls(StitchKind.SC)] * int(token)
        if " " in token:
            left, _, right = token.partition(" ")
            left, right = left.strip(), right.strip()
            if left.isnumeric():
                return [cls.parse(right)] * int(left)
            raise PatternSyntaxError(f"invalid stitch representation: {token!r}")
        return [cls.parse(token)]


@dataclass(frozen=True)
class Row:
    """One row of a pattern: an ordered sequence of stitches."""

    index: int
    stitches: tuple[Stitch, ...] = ()

    def __post_init__(self) -> None:
        # Accept any sequence, store a tuple: the row is frozen and must hash.
        object.__setattr__(self, "stitches", tuple(self.stitches))

    @property
    def stitch_count(self) -> int:
        """Return the number of stitches this row produces."""
        return sum(st.produces() for st in self.stitches)

    @property
    def parent_slots(self) -> int:
        """Return the number of parent stitches this row works into."""
        return sum(st.consumes() for st in self.stitches)

    def pack(self) -> str:
        """Run-length encode back to text, e.g. ``"2 inc, 1 sc"``."""
        if not self.stitches:
            return ""
        parts: list[str] = []
        current, count = self.stitches[0], 1
        for st in self.stitches[1:]:
            if st == current:
                count += 1
            else:
                parts.append(f"{count} {current.to_token()}")
                current, count = st, 1
        parts.append(f"{count} {current.to_token()}")
        return ", ".join(parts)

    def __len__(self) -> int:
        return len(self.stitches)

    def __iter__(self) -> Iterator[Stitch]:
        return iter(self.stitches)


@dataclass(frozen=True)
class RowError:
    """One problem found by :meth:`Pattern.validate`."""

    row_index: int
    detail: str

    def __str__(self) -> str:
        return f"row {self.row_index}: {self.detail}"


@dataclass
class ValidationReport:
    """The result of :meth:`Pattern.validate`."""

    ok: bool
    errors: list[RowError] = field(default_factory=list)

    def message(self) -> str:
        """Return ``"valid"``, or a description of the first problem."""
        if self.ok:
            return "valid"
        return str(self.errors[0]) if self.errors else "invalid"

    def raise_if_invalid(self, name: str = "") -> ValidationReport:
        """Raise :class:`InvalidPatternError` instead of reporting.

        Returns ``self``, so ``pattern.validate().raise_if_invalid()`` chains.

        Parameters:
        - name: Optional pattern name to include in the error message.

        Returns:
        - This report when it is valid.
        """
        if not self.ok:
            where = f"{name}: " if name else ""
            raise InvalidPatternError(where + self.message())
        return self

    def __bool__(self) -> bool:
        return self.ok


class Pattern:
    """A crochet pattern: a name and a sequence of :class:`Row`.

    Immutable; build one with :meth:`from_text` or :meth:`from_rows`.  Parses and
    renders ``Row N [X st]: a, b, c`` text, recomputing row headers rather than
    trusting the counts in the source.
    """

    def __init__(self, name: str = "", rows: Sequence[Row] | None = None) -> None:
        self._name = name
        self._rows: tuple[Row, ...] = tuple(rows) if rows else ()

    @property
    def name(self) -> str:
        """Optional pattern name."""
        return self._name

    @property
    def rows(self) -> tuple[Row, ...]:
        """Pattern rows, in working order."""
        return self._rows

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pattern):
            return NotImplemented
        return (self._name, self._rows) == (other._name, other._rows)

    def __hash__(self) -> int:
        return hash((self._name, self._rows))

    # -- construction ------------------------------------------------------
    @classmethod
    def from_text(cls, text: str, name: str = "") -> Pattern:
        """Parse ``Row N [X st]: a, b, c`` lines, ignoring the row headers.

        Parameters:
        - text: Pattern text with one row per line.
        - name: Optional name to attach to the pattern.

        Returns:
        - The parsed pattern.
        """
        rows: list[Row] = []
        for line in text.split("\n"):
            if ":" not in line:
                continue
            body = line.split(":", 1)[1]
            stitches: list[Stitch] = []
            for token in body.split(","):
                stitches.extend(Stitch.parse_many(token))
            rows.append(Row(len(rows), tuple(stitches)))
        return cls(name, rows)

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[Stitch]], name: str = "") -> Pattern:
        """Build a pattern from row sequences.

        Parameters:
        - rows: One stitch sequence per row.
        - name: Optional name to attach to the pattern.

        Returns:
        - The constructed pattern.
        """
        return cls(name, [Row(i, tuple(r)) for i, r in enumerate(rows)])

    # -- representation ----------------------------------------------------
    def to_text(self) -> str:
        """Render the pattern as recomputed ``Row N [X st]`` text."""
        text = ""
        for row in self.rows:
            text += f"Row {row.index + 1} [{row.stitch_count} st]:  {row.pack()}\n"
        return text

    def __str__(self) -> str:
        return self.to_text()

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)

    # -- info -----------------------------------------------------------
    @property
    def row_count(self) -> int:
        """Number of rows in the pattern."""
        return len(self.rows)

    @property
    def stitch_count(self) -> int:
        """Total stitches, i.e. the number of graph nodes."""
        return sum(row.stitch_count for row in self.rows)

    def row_lengths(self) -> list[int]:
        """Return the produced stitch count of every row."""
        return [row.stitch_count for row in self.rows]

    def validate(self) -> ValidationReport:
        """Check that every row works into exactly the previous row's stitch count.

        Row 0 is the baseline and is not checked.
        """
        errors: list[RowError] = []
        previous: int | None = None
        for row in self.rows:
            if previous is not None and row.parent_slots != previous:
                errors.append(
                    RowError(
                        row.index,
                        f"works into {row.parent_slots} stitches of a {previous}-stitch row",
                    )
                )
            previous = row.stitch_count
        return ValidationReport(not errors, errors)

    # -- topology ----------------------------------------------------------
    def to_graph(self, seed: int = 0) -> StitchGraph:
        """Build the stitch graph.

        One node is created per stitch, with horizontal edges within each row and
        vertical edges down to the row below. Each node gets a placeholder ``pos``
        attribute and each edge a ``weight``.

        Parameters:
        - seed: Seed for the placeholder layout jitter.

        Returns:
        - The stitch graph for this pattern.
        """
        graph = nx.Graph()
        rng = random.Random(seed)
        rows: list[int] = []
        stitch = 0

        # Horizontal edges
        for row_index, row in enumerate(self.rows):
            length = row.stitch_count
            rows.extend([row_index] * length)
            for i in range(length):
                graph.add_node(
                    stitch,
                    pos=[i - (length - 1) / 2, row_index + 1, rng.random() * 10],
                    weight=1,
                )
                if i == 0:
                    # A one-stitch row is horizontally isolated: no self-loop.
                    if length > 1:
                        graph.add_edge(stitch, stitch + length - 1, weight=1 / (2**row_index))
                else:
                    graph.add_edge(stitch, stitch - 1, weight=1 / (2**row_index))
                stitch += 1

        # Vertical edges: each stitch works into `consumes()` slots of the row
        # below, starting at the next unconsumed slot.
        parent = 0  # first stitch of the row below still unconsumed
        child = 0  # first stitch of the current row
        for row_index, row in enumerate(self.rows):
            weighting = 1 / (2**row_index)
            if row_index == 0:
                child = row.stitch_count
                continue
            for st in row:
                n = st.repeat
                if st.kind is StitchKind.DEC:
                    # one child absorbs n+1 parents
                    for i in range(n + 1):
                        graph.add_edge(child, parent + i, weight=weighting)
                    child += 1
                    parent += n + 1
                elif st.kind is StitchKind.INC:
                    # n+1 children all work into one parent
                    for i in range(n + 1):
                        graph.add_edge(child + i, parent, weight=weighting)
                    child += n + 1
                    parent += 1
                else:
                    graph.add_edge(child, parent, weight=weighting)
                    child += 1
                    parent += 1
        return StitchGraph(graph, rows)


class StitchGraph:
    """A stitch graph plus the row index of every node.

    Accessors index arrays by node id, so node labels must be exactly ``0..n-1``;
    that is validated here, at construction.
    """

    def __init__(self, graph: nx.Graph, rows: Sequence[int] | None = None) -> None:
        ids = sorted(graph.nodes())
        if ids != list(range(len(ids))):
            raise UnsolvableGraphError(
                "node labels must be exactly 0..n-1; got "
                f"{ids[:6]}{'...' if len(ids) > 6 else ''}. "
                "Use networkx.convert_node_labels_to_integers first."
            )
        self._graph = graph
        n = graph.number_of_nodes()
        self.rows: list[int] = list(rows) if rows is not None else [0] * n

    @classmethod
    def from_pattern(cls, pattern: Pattern, seed: int = 0) -> StitchGraph:
        """Build a stitch graph from a parsed pattern.

        Parameters:
        - pattern: Pattern to convert.
        - seed: Seed for the placeholder layout jitter.

        Returns:
        - The stitch graph for the pattern.
        """
        return pattern.to_graph(seed)

    @classmethod
    def from_edges(
        cls,
        n: int,
        edges: Sequence[tuple[int, int]],
        rows: Sequence[int] | None = None,
    ) -> StitchGraph:
        """Build directly from an edge list, for imported topology.

        Parameters:
        - n: Number of nodes, labelled ``0..n-1``.
        - edges: Node-id pairs to connect.
        - rows: Optional row index for every node.

        Returns:
        - The stitch graph.
        """
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from([(int(u), int(v)) for u, v in edges])
        return cls(graph, rows)

    # -- topology ----------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of nodes."""
        return self._graph.number_of_nodes()

    @property
    def m(self) -> int:
        """Number of edges."""
        return self._graph.number_of_edges()

    @property
    def graph(self) -> nx.Graph:
        """Return the underlying networkx graph."""
        return self._graph

    def node_ids(self) -> list[int]:
        """Return the node ids in ascending order."""
        return sorted(self._graph.nodes())

    def edge_array(self) -> np.ndarray:
        """Return edges as an ``(m, 2)`` int64 array of node ids."""
        return np.asarray(list(self._graph.edges), dtype=np.int64).reshape(-1, 2)

    def edge_weights(self) -> np.ndarray:
        """Return the edge weight of every edge, in graph order."""
        return np.asarray(
            [d.get("weight", 1.0) for _, _, d in self._graph.edges(data=True)], dtype=float
        )

    def to_networkx(self) -> nx.Graph:
        """Return the underlying networkx graph."""
        return self._graph

    # -- coordinates -------------------------------------------------------
    @property
    def has_positions(self) -> bool:
        """Return whether every node has a ``pos`` attribute."""
        return self.n > 0 and all("pos" in d for _, d in self._graph.nodes(data=True))

    @property
    def positions(self) -> np.ndarray | None:
        """Return ``(n, 3)`` coordinates indexed by node id, or None if unset."""
        if not self.has_positions:
            return None
        x = np.zeros((self.n, 3), dtype=float)
        for node, data in self._graph.nodes(data=True):
            x[int(node)] = data["pos"]
        return x

    @positions.setter
    def positions(self, x: np.ndarray) -> None:
        """Store ``(n, 3)`` coordinates on the graph nodes."""
        x = np.asarray(x, dtype=float).reshape(self.n, 3)
        for node in self._graph.nodes:
            # A list, not an array: keeps the graph networkx-serialisable.
            self._graph.nodes[node]["pos"] = x[int(node)].tolist()

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"StitchGraph(n={self.n}, m={self.m}, rows={len(set(self.rows))})"
