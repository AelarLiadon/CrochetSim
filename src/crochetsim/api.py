"""The one-call facade: pattern text in, positioned certified model out.

:func:`solve` is the whole library in one call.  Everything it returns is also
reachable through the submodules, for callers who want to drive the pieces
themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .embedding import EmbeddingOptimiser, EmbeddingResult, SolverConfig, UnitEdgeSolver
from .metrics import Certificate, Certifier
from .pattern import Pattern, StitchGraph

if TYPE_CHECKING:
    from .display import Camera

__all__ = ["Solution", "certify", "solve"]


@dataclass
class Solution:
    """A solved and certified pattern.

    ``graph.positions`` is already set, so the graph is ready for
    :mod:`crochetsim.display` or further measurement.
    """

    pattern: Pattern
    graph: StitchGraph
    result: EmbeddingResult
    certificate: Certificate
    seed: int | None = None
    artifacts: list[Path] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def x(self) -> np.ndarray:
        """Return ``(n, 3)`` coordinates indexed by node id."""
        positions = self.graph.positions
        if positions is None:
            raise ValueError("solution graph has no positions")
        return positions

    @property
    def is_clean(self) -> bool:
        """Whether the certificate grades this embedding clean."""
        return self.certificate.is_clean()

    @property
    def rows(self) -> int:
        """Number of pattern rows."""
        return self.pattern.row_count

    def describe(self) -> str:
        """Render the embedding and certificate as text."""
        name = self.pattern.name or "pattern"
        return f"{name}: {self.result.describe()}\n{self.certificate.describe()}"

    # -- presentation ------------------------------------------------------
    # Imported inside the methods, so importing crochetsim never imports
    # matplotlib or plotly.
    def save_png(
        self,
        path: str | Path,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
    ) -> Path:
        """Write a PNG of this solution and remember it in :attr:`artifacts`.

        Parameters:
        - path: Destination image path.
        - camera: Viewing angles; defaults to :data:`display.Camera.FRONT`.
        - mark_close: Highlight non-adjacent edges closer than this; 0 disables.
        - title: Figure title.

        Returns:
        - The path written.
        """
        from .display import Viewer

        out = Viewer().save_png(self.graph, path, camera, mark_close, title)
        self.artifacts.append(out)
        return out

    def save_html(
        self,
        path: str | Path,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
        open_browser: bool = False,
    ) -> Path:
        """Write the self-contained HTML model of this solution.

        Parameters:
        - path: Destination HTML path.
        - camera: Viewing angles; defaults to :data:`display.Camera.FRONT`.
        - mark_close: Highlight non-adjacent edges closer than this; 0 disables.
        - title: Figure title.
        - open_browser: Open the finished page in the default browser.

        Returns:
        - The path written.
        """
        from .display import Viewer

        out = Viewer().save_html(self.graph, path, camera, mark_close, title, open_browser)
        self.artifacts.append(out)
        return out

    def show(
        self,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
        path: str | Path | None = None,
    ) -> Path | None:
        """Open the model.

        Uses a browser by default and falls back to a matplotlib window.

        Parameters:
        - camera: Viewing angles; defaults to :data:`display.Camera.FRONT`.
        - mark_close: Highlight non-adjacent edges closer than this; 0 disables.
        - title: Figure title.
        - path: Optional HTML path; a temporary file is used by default.

        Returns:
        - The HTML path, or None when only a window was opened.
        """
        from .display import Viewer

        return Viewer().show(self.graph, camera, mark_close, title, path)


def solve(
    pattern: str | Pattern,
    config: SolverConfig | None = None,
    optimiser: EmbeddingOptimiser | None = None,
    seed: int | None = None,
    tries: int = 5,
) -> Solution:
    """Validate, embed and certify a pattern.

    Parameters:
    - pattern: Pattern text, or an already-parsed
      :class:`~crochetsim.pattern.Pattern`. Invalid patterns are refused before solving happens.
    - config: Solver options.
    - optimiser: Multi-seed embedding optimiser. Overrides ``config`` and ``seed``.
    - seed: Overrides ``config.seed``, and sets the first seed of ``tries``.
    - tries: How many seeds to try, keeping the cleanest embedding. Each try is a
      full solve.

    Returns:
    - A :class:`Solution` with positions assigned to ``solution.graph``.
    """
    if isinstance(pattern, str):
        pattern = Pattern.from_text(pattern)
    if not isinstance(pattern, Pattern):
        raise TypeError(f"expected pattern text or a Pattern, got {type(pattern).__name__}")
    pattern.validate().raise_if_invalid(pattern.name)

    if optimiser is None:
        solver_config = config or SolverConfig()
        if seed is not None:
            solver_config = replace(solver_config, seed=seed)
        optimiser = EmbeddingOptimiser(UnitEdgeSolver(solver_config))

    graph = pattern.to_graph()
    result, certificate = optimiser.best(graph, tries=tries)
    graph.positions = result.x
    return Solution(
        pattern=pattern,
        graph=graph,
        result=result,
        certificate=certificate,
        seed=getattr(optimiser, "last_seed", None),
        seconds=result.time,
    )


def certify(
    graph: StitchGraph,
    x: np.ndarray | None = None,
    certifier: Certifier | None = None,
) -> Certificate:
    """Measure an embedding that has already been solved, without re-solving it.

    Parameters:
    - graph: The stitch graph to measure.
    - x: ``(n, 3)`` coordinates; defaults to ``graph.positions``.
    - certifier: Custom certifier; a default :class:`Certifier` is used otherwise.

    Returns:
    - The measured certificate.
    """
    return (certifier or Certifier()).certify(graph, x)
