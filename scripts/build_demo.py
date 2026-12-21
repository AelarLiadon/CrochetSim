"""Build the interactive demo page for CrochetSim's example patterns.

Writes the MDX page used by the Starlight site plus the JavaScript assets it
loads.  Starlight owns the page shell and typography; the generated page only
adds the example cards, and the models follow the site's light/dark toggle.

Usage::

    uv run python scripts/build_demo.py
    uv run python scripts/build_demo.py --keys all --tries 4
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import crochetsim as cs
from crochetsim.display import Camera, RenderStyle, Viewer, theme_layout

# Marks edges that are too close together
MARK_CLOSE = 0.8

# Patterns to include
DEFAULT_KEYS = [
    "hyperbolic",
    "sphere-small",
    "sphere-large",
    "tube",
    "bowl",
    "circle",
]

# Verdict -> Starlight Aside type
VERDICT_KIND = {"CLEAN": "tip", "TIGHT": "caution", "DEFECTIVE": "danger"}
VERDICT_ICON = {"CLEAN": "approve-check-circle"}
VERDICT_TEXT = {
    "TIGHT": "{pairs} non-adjacent stitch pair(s) come closer than {mark:g} without crossing.",
    "DEFECTIVE": "{pairs} non-adjacent stitch pair(s) come closer than {mark:g}.",
}

# The loader and the stylesheet are hand-written next to the generated assets;
# see docs/public/demo/demo.js and docs/public/demo/demo.css.
LOADER = "demo.js"
STYLESHEET = "demo.css"

# Generated outputs.  The page is part of the Starlight content collection; the
# other assets are served as static files from the site root.
DEFAULT_ASSET_DIR = "docs/public/demo"
DEFAULT_PAGE_PATH = "docs/src/content/docs/demo.mdx"


def _title(key: str) -> str:
    """Return a heading for an example key.

    The section anchor stays the key itself.

    Parameters:
    - key: Catalogue key to turn into a heading.

    Returns:
    - A capitalised, space-separated heading.
    """
    return key.replace("-", " ").capitalize()


def _html_cell(text: str) -> str:
    """Escape text so it cannot break out of an HTML table cell."""
    return html.escape(text)


def _theme(style: RenderStyle) -> dict[str, Any]:
    """``theme_layout`` without the paper colour, so the page background shows."""
    layout = theme_layout(style)
    layout["paper_bgcolor"] = "rgba(0,0,0,0)"
    return layout


def build_card(key: str, tries: int, mark_close: float, camera: Camera) -> dict[str, Any]:
    """Solve one example and collect everything the demo needs to render it.

    Parameters:
    - key: Catalogue key to solve.
    - tries: Number of solver seeds to try.
    - mark_close: Distance below which to highlight non-adjacent pairs.
    - camera: Viewing angles for the figure.

    Returns:
    - Everything a demo card needs, including its plotly figure.
    """
    example = cs.examples.by_key(key)
    solution = cs.solve(example.text, tries=tries)

    viewer = Viewer()
    scene = viewer.scene(solution.graph, mark_close=mark_close, title="")
    figure = viewer.html.figure(scene, camera=camera)

    # The renderer hardcodes a fixed pixel size and a title; the page owns both.
    figure.update_layout(
        title={"text": ""},
        autosize=True,
        width=None,
        height=None,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
    )

    cert = solution.certificate
    pairs = cert.counts.get(mark_close, 0)
    verdict = cert.verdict.name

    return {
        "key": key,
        "tries": tries,
        "mark_close": mark_close,
        "title": _title(key),
        "description": example.description,
        "pattern": example.text.strip("\n"),
        "figure": figure,
        "verdict": verdict,
        "kind": VERDICT_KIND.get(verdict, "note"),
        "verdict_text": VERDICT_TEXT.get(verdict, "").format(mark=mark_close, pairs=pairs),
        "stats": [
            ("stitches", f"{cert.n}"),
            ("unit edges", f"{cert.m}"),
            ("rows", f"{solution.rows}"),
            ("max |len-1|", f"{cert.max_err:.2e}"),
            ("min non-adjacent gap", f"{cert.min_nonadjacent:.4f}"),
            (f"pairs < {mark_close:g}", f"{pairs}"),
            ("solve time", f"{solution.seconds:.1f}s"),
        ],
    }


def solve_cards(
    keys: list[str], tries: int, mark_close: float, camera: Camera | None = None
) -> list[dict[str, Any]]:
    """Solve each key in turn, announcing progress so a slow run is not a mystery.

    Parameters:
    - keys: Catalogue keys to solve.
    - tries: Number of solver seeds to try per pattern.
    - mark_close: Distance below which to highlight non-adjacent pairs.
    - camera: Optional viewing angles; defaults to :data:`display.Camera.FRONT`.

    Returns:
    - One card payload per key.
    """
    camera = camera or Camera()
    cards: list[dict[str, Any]] = []
    for key in keys:
        print(f"solving {key} ...", flush=True)
        cards.append(build_card(key, tries, mark_close, camera))
    return cards


def resolve_keys(parser: argparse.ArgumentParser, spec: str, known: list[str]) -> list[str]:
    """Resolve a ``--keys`` value, or exit with a usage error naming the bad keys.

    Parameters:
    - parser: Parser used to report a usage error.
    - spec: ``"all"``, ``"default"`` or a comma-separated key list.
    - known: Example keys available in the catalogue.

    Returns:
    - The resolved, validated keys.
    """
    if spec == "all":
        keys = list(known)
    elif spec == "default":
        keys = list(DEFAULT_KEYS)
    else:
        keys = [key.strip() for key in spec.split(",")]
    unknown = [key for key in keys if key not in known]
    if unknown:
        parser.error(f"unknown example(s) {unknown}; known: {', '.join(known)}")
    return keys


# ---------------------------------------------------------------------------
# documentation page
# ---------------------------------------------------------------------------
INTRO = """\
---
title: Interactive demo
description: Example patterns with pannable 3D models, written patterns, and code.
---

import { Aside } from '@astrojs/starlight/components';
import DemoAssets from '../../components/DemoAssets.astro';

This page shows examples of crochet patterns that CrochetSim can solve and render in 3D.

*drag to rotate, scroll to zoom, and hover a stitch for its radius, height and row.*

Red edges mark non-adjacent stitch pairs that come closer than {mark:g}, and as such
can't cleanly embed.

<Aside type="note" title="Multiplicity of solutions">

Patterns are modeled as a flexible shell of fabric,
as such there are many solutions to the same pattern.
The demos show one possible solution, which may be partially squished
like a real piece of crochet.

</Aside>
"""

OUTRO = """\
Built by `scripts/build_demo.py` from CrochetSim's built-in example patterns,
rendered with plotly.js {version}.

<DemoAssets />
"""


def _stats_table(stats: list[tuple[str, str]]) -> str:
    """Render the stats as a compact HTML table that Starlight will not pad out."""
    header = "".join(f"<th>{_html_cell(name)}</th>" for name, _ in stats)
    values = "".join(f"<td>{_html_cell(value)}</td>" for _, value in stats)
    return "\n".join(
        [
            '<table class="crochetsim-stats">',
            f"<thead><tr>{header}</tr></thead>",
            f"<tbody><tr>{values}</tr></tbody>",
            "</table>",
        ]
    )


def _reproduce(card: dict[str, Any]) -> str:
    """Return the snippet that regenerates this card so a reader can check it."""
    key = card["key"]
    return "\n".join(
        [
            "```python",
            "import crochetsim as cs",
            "",
            f'solution = cs.solve(cs.examples.by_key("{key}").text, tries={card["tries"]})',
            "print(solution.describe())",
            f"solution.show(mark_close={card['mark_close']:g})",
            "```",
        ]
    )


def _card_mdx(card: dict[str, Any], viewport: int) -> str:
    """Render one example as an MDX section with its model and written pattern."""
    key = card["key"]
    pattern = "\n".join(line for line in card["pattern"].splitlines() if line.strip())
    icon = VERDICT_ICON.get(card["verdict"])
    icon_attr = f' icon="{icon}"' if icon else ""
    verdict_class = card["verdict"].lower()
    verdict = [
        f'<div class="crochetsim-verdict crochetsim-verdict--{verdict_class}">',
        f'<Aside type="{card["kind"]}" title="{card["verdict"]}"{icon_attr}>',
    ]
    if card["verdict_text"]:
        verdict += ["", card["verdict_text"]]
    verdict += ["", "</Aside>", "</div>"]
    return "\n".join(
        [
            f"## {card['title']}",
            "",
            card["description"],
            "",
            *verdict,
            "",
            f'<div data-viz="{key}" style="height: {viewport}px"></div>',
            "",
            _stats_table(card["stats"]),
            "",
            _reproduce(card),
            "",
            "<details>",
            "<summary>Written pattern</summary>",
            "",
            "```text",
            pattern,
            "```",
            "",
            "</details>",
            "",
        ]
    )


def render_mdx(cards: list[dict[str, Any]], mark_close: float, viewport: int) -> str:
    """Render the Starlight MDX page from solved cards.

    Everything here is a construct Starlight already styles.

    Parameters:
    - cards: Solved example payloads.
    - mark_close: Distance labelled in the page introduction.
    - viewport: Height in pixels of each interactive model.

    Returns:
    - The MDX page source.
    """
    from plotly.offline import get_plotlyjs_version

    body = "\n".join(_card_mdx(card, viewport) for card in cards)
    return "\n".join(
        [
            INTRO.replace("{mark:g}", f"{mark_close:g}"),
            body,
            OUTRO.format(version=get_plotlyjs_version()),
            "",
        ]
    )


def render_figures_js(cards: list[dict[str, Any]]) -> str:
    """Render every figure plus one colour overlay per scheme as one asset.

    Only the colours differ between schemes, so shipping the traces once and
    overlaying a small theme keeps the page from doubling in size.

    Parameters:
    - cards: Solved example payloads.

    Returns:
    - The generated JavaScript asset.
    """
    payload = {
        "figures": {card["key"]: json.loads(card["figure"].to_json()) for card in cards},
        "themes": {
            "light": _theme(RenderStyle.LIGHT),
            "dark": _theme(RenderStyle.DARK),
        },
    }
    return "window.crochetsim = " + json.dumps(payload, separators=(",", ":")) + ";\n"


def write_page(
    cards: list[dict[str, Any]],
    asset_dir: Path,
    page_path: Path,
    mark_close: float,
    viewport: int,
) -> list[Path]:
    """Write the MDX page and the JavaScript assets it loads.

    Parameters:
    - cards: Solved example payloads.
    - asset_dir: Directory that receives the JavaScript assets.
    - page_path: Path of the generated MDX page.
    - mark_close: Distance labelled in the page introduction.
    - viewport: Height in pixels of each interactive model.

    Returns:
    - The paths written.
    """
    for name in (LOADER, STYLESHEET):
        sibling = asset_dir / name
        if not sibling.exists():
            raise SystemExit(f"missing {sibling}; the demo page loads it as a sibling")

    from plotly.offline import get_plotlyjs

    asset_dir.mkdir(parents=True, exist_ok=True)
    page_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for path, text in (
        (page_path, render_mdx(cards, mark_close, viewport)),
        (asset_dir / "figures.js", render_figures_js(cards)),
        (asset_dir / "plotly.min.js", get_plotlyjs()),
    ):
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """Generate the Starlight demo page and its assets.

    Parameters:
    - argv: Optional command-line arguments; defaults to ``sys.argv``.

    Returns:
    - Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="asset directory (default docs/public/demo)",
    )
    parser.add_argument(
        "--page",
        default=None,
        help="generated page path (default docs/src/content/docs/demo.mdx)",
    )
    parser.add_argument(
        "--keys",
        default="default",
        help="'default', 'all', or a comma-separated subset of example keys",
    )
    parser.add_argument("--tries", type=int, default=2, help="solver seeds per pattern")
    parser.add_argument(
        "--mark-close",
        type=float,
        default=MARK_CLOSE,
        help="flag non-adjacent edge pairs closer than this",
    )
    parser.add_argument(
        "--viewport",
        type=int,
        default=560,
        help="height in pixels of each interactive model",
    )
    args = parser.parse_args(argv)

    known = cs.examples.keys()
    keys = resolve_keys(parser, args.keys, known)
    cards = solve_cards(keys, args.tries, args.mark_close)

    asset_dir = Path(args.out or DEFAULT_ASSET_DIR)
    page_path = Path(args.page or DEFAULT_PAGE_PATH)
    written = write_page(cards, asset_dir, page_path, args.mark_close, args.viewport)
    total = sum(path.stat().st_size for path in written)
    print(
        f"wrote {page_path} plus {len(written) - 1} assets "
        f"({total / 1024 / 1024:.1f} MB, {len(cards)} patterns)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
