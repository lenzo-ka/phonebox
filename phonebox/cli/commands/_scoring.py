"""Load a saved pronunciation scorer and protect its input files."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...converter import G2P
from ...core.multigram_g2p import MultigramG2P, MultigramScorer
from ...utils.io import paths_refer_to_same_file


def add_score_beam(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--score-beam",
        type=int,
        default=0,
        help="Approximate multigram scoring with this many histories per position (default: 0, exact)",
    )


def load_scorer(
    model: Path, output: str | Path | None, beam: int
) -> G2P | MultigramScorer:
    """Accept a CART file or a multigram stem or sidecar."""
    stem = model
    for suffix in (".units.json", ".lm.json"):
        if model.name.endswith(suffix):
            stem = model.with_name(model.name.removesuffix(suffix))
            break
    units, lm = MultigramG2P.export_paths(stem)
    if output is not None and any(
        paths_refer_to_same_file(path, output) for path in (stem, units, lm)
    ):
        raise ValueError("score output must differ from the model and its artifacts")
    if stem != model or units.is_file():
        try:
            multigram, actual_lm = MultigramG2P._load_with_lm_path(stem)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"invalid multigram model: {error}") from error
        if output is not None and paths_refer_to_same_file(actual_lm, output):
            raise ValueError(
                "score output must differ from the model and its artifacts"
            )
        return multigram.prepare_scorer(beam=beam)
    if beam:
        raise ValueError("--score-beam requires a multigram model")
    return G2P(model=model, use_dict_fallback=False)
