"""Presentation: turn a positioned stitch graph into visuals.

Matplotlib PNGs, an interactive matplotlib window, a self-contained plotly HTML
model and the face-coloured view.
"""

from __future__ import annotations

import math
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ._errors import MissingDependencyError, MissingPositionsError
from .pattern import StitchGraph

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .metrics import FaceSet, ProximityReport, SelfIntersectionDetector

__all__ = [
    "Camera",
    "EqualAxes",
    "FaceRenderer",
    "HtmlRenderer",
    "MatplotlibBackend",
    "OverlapHighlight",
    "PngRenderer",
    "RenderStyle",
    "Renderer",
    "SceneModel",
    "Viewer",
    "WindowRenderer",
    "theme_layout",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _unique_temp_path(suffix: str) -> Path:
    """A fresh file in the system temp directory, unique to this call."""
    handle, name = tempfile.mkstemp(prefix="crochetsim_", suffix=suffix)
    os.close(handle)
    return Path(name)


# ---------------------------------------------------------------------------
# value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    """Viewing angles, in degrees.  :data:`Camera.FRONT` and :data:`Camera.SIDE`
    are the two preset cameras."""

    elev: float = 22.0
    azim: float = 30.0

    FRONT: ClassVar[Camera]
    SIDE: ClassVar[Camera]

    def eye(self, distance: float = 2.2) -> dict[str, float]:
        """Return the unit-sphere eye position for plotly's ``scene.camera``.

        Parameters:
        - distance: Distance of the camera from the origin.

        Returns:
        - Plotly camera coordinates.
        """
        el, az = math.radians(self.elev), math.radians(self.azim)
        return {
            "x": distance * math.cos(el) * math.cos(az),
            "y": distance * math.cos(el) * math.sin(az),
            "z": distance * math.sin(el),
        }


Camera.FRONT = Camera(22.0, 30.0)
Camera.SIDE = Camera(66.0, 140.0)


@dataclass(frozen=True)
class RenderStyle:
    """Appearance knobs shared by every renderer.

    The colour fields describe the whole figure rather than just its paper: the
    background, the scene's axis planes and grid, the text and the legend chip.
    Together they carry enough to draw against either colour scheme, which is
    what :data:`RenderStyle.LIGHT` and :data:`RenderStyle.DARK` are for.
    """

    figsize: tuple[float, float] = (6.2, 6.2)
    linewidth: float = 0.6
    dpi: int = 110
    node_size: float = 2.4
    cmap: str = "viridis"
    edge_color: str = "#8a94a6"
    overlap_color: str = "#ff2d2d"
    background: str = "#0b0d10"
    axis_background: str = "#101216"
    axis_grid: str = "#2a2f38"
    font_color: str = "#c9d1d9"
    legend_background: str = "rgba(0,0,0,0.5)"

    DARK: ClassVar[RenderStyle]
    LIGHT: ClassVar[RenderStyle]


# Filled in below the class body, like Camera.FRONT and Camera.SIDE.
RenderStyle.DARK = RenderStyle()
RenderStyle.LIGHT = RenderStyle(
    background="#ffffff",
    axis_background="#f2f4f7",
    axis_grid="#d5dae1",
    font_color="#1f2430",
    legend_background="rgba(255,255,255,0.65)",
)


def _theme_axis(style: RenderStyle) -> dict[str, Any]:
    """The plotly scene is styled axis by axis, so each axis needs its own copy."""
    return {
        "showbackground": True,
        "backgroundcolor": style.axis_background,
        "gridcolor": style.axis_grid,
        "zerolinecolor": style.axis_grid,
        "showticklabels": False,
        "title": "",
    }


def theme_layout(style: RenderStyle) -> dict[str, Any]:
    """Return the colour-carrying part of a plotly layout.

    The result is nested for :meth:`plotly.graph_objects.Figure.update_layout`, so
    it can recolour a figure without rebuilding its traces::

        figure.update_layout(theme_layout(RenderStyle.LIGHT))

    Parameters:
    - style: Colour scheme to apply.

    Returns:
    - A plotly layout mapping.
    """
    return {
        "paper_bgcolor": style.background,
        "font": {"color": style.font_color},
        "legend": {"bgcolor": style.legend_background},
        "scene": {axis: _theme_axis(style) for axis in ("xaxis", "yaxis", "zaxis")},
    }


@dataclass(frozen=True)
class OverlapHighlight:
    """Edges to draw in the warning colour.

    ``edge_indices`` index into the scene's edge array, so ``len`` counts edges,
    not close pairs.
    """

    threshold: float = 0.0
    edge_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def active(self) -> bool:
        """Return whether any edge is highlighted."""
        return int(np.size(self.edge_indices)) > 0

    @property
    def count(self) -> int:
        """Number of highlighted edges."""
        return int(np.size(self.edge_indices))

    @classmethod
    def empty(cls) -> OverlapHighlight:
        """Return a highlight with no edges."""
        return cls(0.0, np.zeros(0, dtype=np.int64))

    @classmethod
    def from_report(
        cls, report: ProximityReport, threshold: float | None = None
    ) -> OverlapHighlight:
        """Build from a ``metrics.ProximityReport``, using its ``close_pairs``.

        Parameters:
        - report: Proximity measurement to highlight.
        - threshold: Distance label; defaults to the report's smallest threshold.

        Returns:
        - The corresponding overlap highlight.
        """
        pairs = np.asarray(getattr(report, "close_pairs", []), dtype=np.int64)
        pairs = pairs.reshape(-1, 2)
        edges = np.unique(pairs.ravel()) if pairs.size else np.zeros(0, dtype=np.int64)
        if threshold is None:
            thresholds = getattr(report, "thresholds", None) or (0.0,)
            threshold = float(min(thresholds))
        return cls(float(threshold), edges.astype(np.int64))

    def describe(self) -> str:
        """Render the highlight as text."""
        if not self.active():
            return "no overlaps highlighted"
        return f"{self.count} edges closer than {self.threshold:g} to a non-adjacent edge"


@dataclass
class SceneModel:
    """Coordinates, edges and the overlap highlight that a renderer draws."""

    x: np.ndarray
    edges: np.ndarray
    node_rows: np.ndarray | None = None
    highlight: OverlapHighlight | None = None
    title: str = ""

    @classmethod
    def from_graph(
        cls,
        graph: StitchGraph,
        x: np.ndarray | None = None,
        highlight: OverlapHighlight | None = None,
        title: str = "",
    ) -> SceneModel:
        """Read coordinates and edges off a :class:`pattern.StitchGraph`.

        Coordinates come from ``graph.positions``, indexed by node id, and must
        already be set.  ``node_rows`` defaults to ``graph.rows``.

        Parameters:
        - graph: The positioned stitch graph.
        - x: Optional coordinates; defaults to ``graph.positions``.
        - highlight: Optional overlap highlight to draw.
        - title: Figure title.

        Returns:
        - The scene model.
        """
        if x is None:
            x = graph.positions
            if x is None:
                raise MissingPositionsError(
                    "graph has no positions; solve it first, e.g. "
                    "result = embedding.UnitEdgeSolver().solve(graph); "
                    "graph.positions = result.x"
                )
        x = np.asarray(x, dtype=float).reshape(graph.n, 3)
        row_array = np.asarray(graph.rows, dtype=np.int64)
        node_rows: np.ndarray | None = row_array if row_array.shape == (graph.n,) else None
        return cls(x, graph.edge_array(), node_rows, highlight, title)

    @property
    def n(self) -> int:
        """Number of nodes in the scene."""
        return len(self.x)

    @property
    def m(self) -> int:
        """Number of edges in the scene."""
        return len(self.edges)

    @property
    def radius(self) -> np.ndarray:
        """Distance of every node from the scene centroid."""
        return np.linalg.norm(self.x - self.x.mean(0), axis=1)

    def segments(self, pairs: np.ndarray | None = None) -> np.ndarray:
        """Convert node pairs to one ``(3k, 3)`` array with NaN separators.

        A 3D line trace draws one polyline, so ``m`` disjoint segments become a single
        trace with NaNs interleaved.

        Parameters:
        - pairs: Optional ``(k, 2)`` node pairs; defaults to every scene edge.

        Returns:
        - The interleaved segment coordinates.
        """
        pairs = self.edges if pairs is None else np.asarray(pairs, dtype=np.int64)
        pairs = pairs.reshape(-1, 2)
        pts = np.full((len(pairs), 3, 3), np.nan)
        if len(pairs):
            pts[:, 0, :] = self.x[pairs[:, 0]]
            pts[:, 1, :] = self.x[pairs[:, 1]]
        return pts.reshape(-1, 3)

    def highlight_mask(self) -> np.ndarray:
        """Boolean ``(m,)`` mask of edges taking part in an overlap."""
        mask = np.zeros(self.m, dtype=bool)
        if self.highlight is not None and self.highlight.active():
            mask[np.asarray(self.highlight.edge_indices, dtype=np.int64)] = True
        return mask

    def split_by_highlight(self) -> tuple[np.ndarray, np.ndarray]:
        """``(normal_edges, highlighted_edges)`` as ``(k, 2)`` index pairs."""
        if self.m == 0:
            empty = np.zeros((0, 2), dtype=np.int64)
            return empty, empty
        mask = self.highlight_mask()
        return self.edges[~mask], self.edges[mask]


# ---------------------------------------------------------------------------
# matplotlib backend
# ---------------------------------------------------------------------------
class MatplotlibBackend:
    """Chooses matplotlib's process-global backend.

    Saving a figure needs no display; opening a window needs a GUI backend.  The
    previous backend is restored once nothing is left open, and switching is
    refused while any figure is open, because ``matplotlib.use(force=True)`` closes
    open figures.
    """

    GUI_BACKENDS: ClassVar[tuple[str, ...]] = ("TkAgg", "QtAgg", "Qt5Agg", "WXAgg", "MacOSX")

    @staticmethod
    @contextmanager
    def activate(interactive: bool = False) -> Iterator[None]:
        """Select a suitable backend for the duration of the context.

        Parameters:
        - interactive: Require a GUI backend instead of the headless one.

        Yields:
        - Nothing, while the selected backend is active.
        """
        import matplotlib

        previous = matplotlib.get_backend()
        switched = False

        if interactive:
            if previous.lower() == "agg":
                for candidate in MatplotlibBackend.GUI_BACKENDS:
                    try:
                        matplotlib.use(candidate, force=True)
                        switched = True
                        break
                    except Exception:
                        continue
        else:
            try:
                import matplotlib.pyplot as plt

                busy = bool(plt.get_fignums())
            except Exception:
                busy = True  # cannot tell -> do not risk closing anything
            if previous.lower() != "agg" and not busy:
                try:
                    matplotlib.use("Agg", force=True)
                    switched = True
                except Exception:
                    switched = False

        try:
            yield
        finally:
            # Restore the process-global backend, but never while a figure is
            # still open: switching would destroy a live window.  Once nothing is
            # open the backend is put back, so opening a viewer does not change
            # how every later call in the process behaves.
            if switched:
                try:
                    import matplotlib.pyplot as plt

                    live = bool(plt.get_fignums())
                except Exception:
                    live = True  # cannot tell -> do not risk closing anything
                if not live:
                    with suppress(Exception):
                        matplotlib.use(previous, force=True)

    @staticmethod
    def available() -> str:
        """Return the active matplotlib backend name."""
        import matplotlib

        return matplotlib.get_backend()


# ---------------------------------------------------------------------------
# axis helpers
# ---------------------------------------------------------------------------
class EqualAxes:
    """Make a 3D box cubic, so spheres look spherical."""

    @staticmethod
    def format(ax: Any) -> None:
        """Turn the grid off, hide tick labels and label the xyz axes.

        Parameters:
        - ax: Matplotlib 3D axes to format.
        """
        ax.grid(False)
        for dim in (ax.xaxis, ax.yaxis, ax.zaxis):
            dim.set_ticks([])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    @staticmethod
    def apply(ax: Any, x: np.ndarray | None = None) -> None:
        """Set cube-equal limits, around ``x`` or around the current limits.

        Parameters:
        - ax: Matplotlib 3D axes to resize.
        - x: Optional coordinates used to centre and size the box.
        """
        setters = (ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d)
        if x is not None:
            x = np.asarray(x, dtype=float).reshape(-1, 3)
            centre = x.mean(0)
            half = 0.55 * np.abs(x - centre).max() * 1.02
            for setter, c in zip(setters, centre, strict=True):
                setter(float(c - half), float(c + half))
        else:
            limits = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
            radius = 0.5 * max(abs(lo[1] - lo[0]) for lo in limits)
            for setter, lo in zip(setters, limits, strict=True):
                middle = float(np.mean(lo))
                setter(middle - radius, middle + radius)
        ax.set_box_aspect((1, 1, 1))


# ---------------------------------------------------------------------------
# renderers
# ---------------------------------------------------------------------------
class Renderer(ABC):
    """Base class for the three output backends.

    ``render`` returns the path written, or None when it only opened a window.
    The file-writing backends reject a missing ``path``, so no library call can
    write into the caller's directory.
    """

    @abstractmethod
    def render(
        self,
        scene: SceneModel,
        path: str | Path | None = None,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
    ) -> Path | None:
        """Write the scene, or open it in a window.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - path: Destination path, when the renderer writes a file.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.

        Returns:
        - The path written, or None when only a window was opened.
        """
        raise NotImplementedError


class PngRenderer(Renderer):
    """Static PNG via matplotlib.

    Uses a bare :class:`matplotlib.figure.Figure` rather than ``pyplot``, so the path
    is safe headless.
    """

    def render(
        self,
        scene: SceneModel,
        path: str | Path | None = None,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
    ) -> Path:
        """Write a PNG to ``path``, creating parent directories as needed.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - path: Destination image path.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.

        Returns:
        - The path written.
        """
        if path is None:
            raise ValueError("PngRenderer requires a destination path")
        style = style or RenderStyle()
        camera = camera or Camera()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with MatplotlibBackend.activate(interactive=False):
            fig = self.figure(scene, style, camera)
            fig.savefig(path, dpi=style.dpi, bbox_inches="tight")
            fig.clear()
        return path

    def figure(
        self,
        scene: SceneModel,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
    ) -> Figure:
        """Build the matplotlib figure for ``scene`` without saving it.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.

        Returns:
        - The matplotlib figure.
        """
        import matplotlib
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers "3d")
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        style = style or RenderStyle()
        camera = camera or Camera()
        fig = Figure(figsize=style.figsize)
        ax = fig.add_subplot(111, projection="3d")

        segments = (
            np.stack([scene.x[scene.edges[:, 0]], scene.x[scene.edges[:, 1]]], axis=1)
            if scene.m
            else np.zeros((0, 2, 3))
        )
        mask = scene.highlight_mask()
        if mask.any():
            colours = np.where(
                mask[:, None],
                np.array([[0.85, 0.1, 0.1, 1.0]]),
                np.array([[0.55, 0.55, 0.55, 1.0]]),
            )
        else:
            depth = segments[:, :, 2].mean(1) if scene.m else np.zeros(0)
            depth = (depth - depth.min()) / max(np.ptp(depth), 1e-9) if scene.m else depth
            colours = matplotlib.colormaps[style.cmap](0.1 + 0.9 * depth)
        if scene.m:
            ax.add_collection3d(
                Line3DCollection(segments, colors=colours, linewidths=style.linewidth)
            )
        ax.scatter(
            scene.x[:, 0], scene.x[:, 1], scene.x[:, 2], s=3, c=scene.x[:, 2], cmap=style.cmap
        )
        EqualAxes.apply(ax, scene.x)
        ax.view_init(elev=camera.elev, azim=camera.azim)
        ax.set_axis_off()
        if scene.title:
            ax.set_title(scene.title, fontsize=8.5)
        return fig


class WindowRenderer(Renderer):
    """Interactive matplotlib window: left-drag orbits, right-drag pans, scroll zooms.

    Needs a real GUI backend; under Agg the window cannot be interacted with.
    """

    def render(
        self,
        scene: SceneModel,
        path: str | Path | None = None,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
    ) -> Path | None:
        """Show an interactive window, optionally saving a PNG first.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - path: Optional PNG path to write before showing.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.

        Returns:
        - The path written, or None when no path was given.
        """
        style = style or RenderStyle()
        camera = camera or Camera()
        with MatplotlibBackend.activate(interactive=True):
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            fig = plt.figure(figsize=(9.5, 8.5))
            ax = fig.add_subplot(111, projection="3d")

            if scene.m:
                segments = np.stack(
                    [scene.x[scene.edges[:, 0]], scene.x[scene.edges[:, 1]]], axis=1
                )
                mask = scene.highlight_mask()
                widths: Any
                if mask.any():
                    colours = np.where(
                        mask[:, None],
                        np.array([[0.85, 0.1, 0.1, 1.0]]),
                        np.array([[0.6, 0.6, 0.6, 1.0]]),
                    )
                    widths = np.where(mask, 1.5, 0.5)
                else:
                    depth = segments[:, :, 2].mean(1)
                    depth = (depth - depth.min()) / max(np.ptp(depth), 1e-9)
                    colours, widths = (
                        plt.get_cmap(style.cmap)(0.1 + 0.9 * depth),
                        style.linewidth,
                    )
                ax.add_collection3d(Line3DCollection(segments, colors=colours, linewidths=widths))
            ax.scatter(
                scene.x[:, 0], scene.x[:, 1], scene.x[:, 2], s=4, c=scene.x[:, 2], cmap=style.cmap
            )
            EqualAxes.apply(ax, scene.x)
            ax.view_init(elev=camera.elev, azim=camera.azim)
            ax.set_axis_off()
            if scene.title:
                ax.set_title(scene.title, fontsize=9)

            if path:
                path = Path(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=style.dpi, bbox_inches="tight")
            print("matplotlib viewer: left-drag orbits, right-drag pans, scroll zooms.")
            print("  (install plotly for a smoother browser viewer: uv add plotly)")
            plt.show()
        return Path(path) if path else None


class HtmlRenderer(Renderer):
    """Self-contained plotly HTML model.

    With ``offline=True`` plotly.js is inlined, so the file opens without network
    access.
    """

    def __init__(self, width: int = 1000, height: int = 820) -> None:
        self.width = width
        self.height = height

    def render(
        self,
        scene: SceneModel,
        path: str | Path | None = None,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
        offline: bool = True,
        open_browser: bool = False,
    ) -> Path:
        """Write the HTML to ``path``, creating parent directories as needed.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - path: Destination HTML path.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.
        - offline: Inline plotly.js instead of loading it from a CDN.
        - open_browser: Open the finished page in the default browser.

        Returns:
        - The path written.
        """
        if path is None:
            raise ValueError("HtmlRenderer requires a destination path")
        fig = self.figure(scene, style, camera)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(path),
            include_plotlyjs=True if offline else "cdn",
            config={
                "scrollZoom": True,
                "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "scale": 2},
            },
        )
        if open_browser:
            import webbrowser

            # as_uri() gives a file:/// URL; hand-built file:// paths do not
            # resolve reliably on Windows.
            webbrowser.open(path.resolve().as_uri())
        return path

    def figure(
        self,
        scene: SceneModel,
        style: RenderStyle | None = None,
        camera: Camera | None = None,
    ) -> Any:
        """Build the plotly figure for ``scene`` without writing it.

        Parameters:
        - scene: Coordinates, edges and highlight to draw.
        - style: Optional colour scheme.
        - camera: Optional viewing angles.

        Returns:
        - The plotly figure.
        """
        import plotly.graph_objects as go

        style = style or RenderStyle()
        camera = camera or Camera()
        normal, close = scene.split_by_highlight()
        traces = []

        if len(close):
            f = scene.segments(close)
            label = scene.highlight.describe() if scene.highlight else f"{len(close)} edges"
            traces.append(
                go.Scatter3d(
                    x=f[:, 0],
                    y=f[:, 1],
                    z=f[:, 2],
                    mode="lines",
                    line={"color": style.overlap_color, "width": 4},
                    name=label,
                    hoverinfo="skip",
                )
            )

        if len(normal):
            f = scene.segments(normal)
            traces.append(
                go.Scatter3d(
                    x=f[:, 0],
                    y=f[:, 1],
                    z=f[:, 2],
                    mode="lines",
                    line={"color": style.edge_color, "width": 1.6},
                    name=f"{len(normal)} unit edges",
                    hoverinfo="skip",
                )
            )

        centre = scene.x.mean(0)
        radius = scene.radius
        if scene.node_rows is not None:
            colour, cbar = scene.node_rows.astype(float), "row"
        else:
            colour, cbar = scene.x[:, 2] - centre[2], "height"
        text = [
            f"stitch {i}<br>radius {radius[i]:.3f}<br>height {scene.x[i, 2] - centre[2]:.3f}"
            + (f"<br>row {int(scene.node_rows[i])}" if scene.node_rows is not None else "")
            for i in range(scene.n)
        ]
        traces.append(
            go.Scatter3d(
                x=scene.x[:, 0],
                y=scene.x[:, 1],
                z=scene.x[:, 2],
                mode="markers",
                marker={
                    "size": style.node_size,
                    "color": colour,
                    "colorscale": "Viridis",
                    "showscale": True,
                    "line": {"width": 0},
                    "colorbar": {
                        "title": {"text": cbar, "side": "right"},
                        "thickness": 14,
                        "len": 0.6,
                        "x": 0.92,
                    },
                },
                text=text,
                hovertemplate="%{text}<extra></extra>",
                name=f"{scene.n} stitches",
            )
        )

        layout = theme_layout(style)
        layout["scene"] |= {"aspectmode": "data", "camera": {"eye": camera.eye()}}
        layout["font"] |= {"size": 11}
        layout["legend"] |= {"x": 0.01, "y": 0.01, "font": {"size": 10}}
        layout |= {
            "title": {"text": scene.title, "x": 0.01, "y": 0.97, "font": {"size": 13}},
            "margin": {"l": 0, "r": 0, "t": 52, "b": 0},
            "width": self.width,
            "height": self.height,
        }
        fig = go.Figure(data=traces)
        fig.update_layout(layout)
        return fig


class FaceRenderer:
    """Face-coloured 3D view.

    Takes coordinates from the graph and faces from ``metrics.FaceSet``.  Returns the
    number of faces drawn.
    """

    def draw(
        self,
        graph: StitchGraph,
        faces: FaceSet | Sequence[Sequence[int]] | None,
        camera: Camera | None = None,
        max_size: int = 8,
        title: str = "",
    ) -> int:
        """Show the coloured faces in an interactive window.

        Parameters:
        - graph: The positioned stitch graph.
        - faces: A :class:`metrics.FaceSet` or a sequence of face cycles.
        - camera: Optional viewing angles.
        - max_size: Largest face, in nodes, to draw.
        - title: Figure title.

        Returns:
        - Number of faces drawn.
        """
        x = graph.positions
        if x is None:
            raise MissingPositionsError("graph has no positions; solve it before drawing faces")
        face_source: Any = getattr(faces, "faces", None) or faces
        if face_source is None:
            raise ValueError("faces are required to draw a face view")
        face_list = [list(f) for f in face_source]
        face_list = [f for f in face_list if 3 <= len(f) <= max_size]
        if not face_list:
            raise ValueError(f"no faces with 3..{max_size} nodes to draw")

        camera = camera or Camera()
        with MatplotlibBackend.activate(interactive=True):
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            polys = [x[np.asarray(f, dtype=int)] for f in face_list]
            heights = np.array([p.mean(axis=0)[2] for p in polys])

            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
            colours = plt.get_cmap("viridis")(plt.Normalize(heights.min(), heights.max())(heights))
            ax.add_collection(Poly3DCollection(polys, facecolors=colours, edgecolor="black"))
            EqualAxes.apply(ax, x)
            ax.view_init(elev=camera.elev, azim=camera.azim)
            ax.set_axis_off()
            if title:
                ax.set_title(title, fontsize=8.5)
            plt.show()
        return len(polys)


# ---------------------------------------------------------------------------
# facade
# ---------------------------------------------------------------------------
class Viewer:
    """Coordinates, the overlap measurement and the renderers, in one place."""

    def __init__(
        self,
        detector: SelfIntersectionDetector | None = None,
        png: PngRenderer | None = None,
        html: HtmlRenderer | None = None,
        window: WindowRenderer | None = None,
    ) -> None:
        self._detector: SelfIntersectionDetector | None = detector
        self.png = png or PngRenderer()
        self.html = html or HtmlRenderer()
        self.window = window or WindowRenderer()

    # -- measurement -------------------------------------------------------
    def detector(self) -> SelfIntersectionDetector:
        """Return the lazily created self-intersection detector."""
        if self._detector is None:
            from .metrics import SelfIntersectionDetector

            self._detector = SelfIntersectionDetector()
        return self._detector

    def highlight(
        self, graph: StitchGraph, x: np.ndarray | None = None, mark_close: float = 0.0
    ) -> OverlapHighlight | None:
        """Return edges taking part in a non-adjacent pair closer than ``mark_close``.

        Returns None when ``mark_close`` is 0.

        Parameters:
        - graph: The stitch graph to measure.
        - x: Optional coordinates; defaults to ``graph.positions``.
        - mark_close: Distance below which to flag a pair.

        Returns:
        - The overlap highlight, or None when highlighting is disabled.
        """
        if mark_close <= 0:
            return None
        x = graph.positions if x is None else np.asarray(x, dtype=float)
        report = self.detector().proximity(graph, x, thresholds=(mark_close,))
        return OverlapHighlight.from_report(report, mark_close)

    def scene(self, graph: StitchGraph, mark_close: float = 0.0, title: str = "") -> SceneModel:
        """Build the drawable scene for a positioned graph.

        Parameters:
        - graph: The positioned stitch graph.
        - mark_close: Distance below which to highlight non-adjacent pairs.
        - title: Figure title.

        Returns:
        - The scene model.
        """
        x = graph.positions
        if x is None:
            raise MissingPositionsError(
                "graph has no positions; solve it first, e.g. "
                "result = embedding.UnitEdgeSolver().solve(graph); "
                "graph.positions = result.x"
            )
        return SceneModel.from_graph(graph, x, self.highlight(graph, x, mark_close), title)

    # -- outputs -----------------------------------------------------------
    @staticmethod
    def _missing_view(exc: ImportError) -> MissingDependencyError:
        """Turn a bare ImportError into something that names the fix."""
        return MissingDependencyError(
            f"rendering needs {exc.name or 'an optional dependency'}, which is not "
            "installed; add the view extras with: pip install 'crochetsim[view]'"
        )

    def save_png(
        self,
        graph: StitchGraph,
        path: str | Path,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
        style: RenderStyle | None = None,
    ) -> Path:
        """Write a PNG of ``graph`` and return its path.

        Parameters:
        - graph: The positioned stitch graph.
        - path: Destination image path.
        - camera: Optional viewing angles.
        - mark_close: Distance below which to highlight non-adjacent pairs.
        - title: Figure title.
        - style: Optional colour scheme.

        Returns:
        - The path written.
        """
        scene = self.scene(graph, mark_close, title)
        try:
            return self.png.render(scene, path, style, camera)
        except ImportError as exc:
            raise self._missing_view(exc) from exc

    def save_html(
        self,
        graph: StitchGraph,
        path: str | Path,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
        open_browser: bool = False,
    ) -> Path:
        """Write a self-contained HTML model of ``graph`` and return its path.

        Parameters:
        - graph: The positioned stitch graph.
        - path: Destination HTML path.
        - camera: Optional viewing angles.
        - mark_close: Distance below which to highlight non-adjacent pairs.
        - title: Figure title.
        - open_browser: Open the finished page in the default browser.

        Returns:
        - The path written.
        """
        scene = self.scene(graph, mark_close, title)
        try:
            return self.html.render(scene, path, None, camera, open_browser=open_browser)
        except ImportError as exc:
            raise self._missing_view(exc) from exc

    def show(
        self,
        graph: StitchGraph,
        camera: Camera | None = None,
        mark_close: float = 0.0,
        title: str = "",
        path: str | Path | None = None,
    ) -> Path | None:
        """Open a pannable model in a browser, or a matplotlib window as fallback.

        Writes the standalone HTML and opens its file URI.

        Parameters:
        - graph: The positioned stitch graph.
        - camera: Optional viewing angles.
        - mark_close: Distance below which to highlight non-adjacent pairs.
        - title: Figure title.
        - path: Optional HTML path; a temporary file is used by default.

        Returns:
        - The HTML path, or None when only a window was opened.
        """
        scene = self.scene(graph, mark_close, title)
        try:
            import plotly.graph_objects as _go  # noqa: F401
        except ImportError:
            try:
                return self.window.render(scene, None, None, camera)
            except ImportError as exc:
                raise self._missing_view(exc) from exc
        target = Path(path) if path else _unique_temp_path(".html")
        return self.html.render(scene, target, None, camera, open_browser=True)
