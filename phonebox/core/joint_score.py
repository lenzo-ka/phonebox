"""Forward and Viterbi scores for complete multigram pronunciations."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from heapq import nlargest

from ..pronunciation_scoring import PronunciationScore, ScoreMethod, add_log_mass
from .joint_decode import _matching_units, _State, validate_decode_beam
from .multigram_align import Unit
from .multigram_lm import MultigramLM
from .nbest import validate_nbest_count

_Phones = tuple[str, ...]
_MAX_HISTORIES = 100_000


@dataclass(frozen=True)
class JointScore:
    """Total joint log mass and the highest-probability complete alignment."""

    joint_log_probability: float | None
    best_log_probability: float | None
    best_path: tuple[Unit, ...]


@dataclass(frozen=True)
class MultigramScore(PronunciationScore):
    """Conditional score, joint alignment scores and spelling marginal."""

    model_type = "multigram"
    joint_log_probability: float | None
    best_log_probability: float | None
    best_path: tuple[Unit, ...]
    spelling_log_probability: float | None
    approximate: bool
    search_approximate: bool

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            "joint_log_probability": self.joint_log_probability,
            "best_log_probability": self.best_log_probability,
            "best_path": [
                [list(letters), list(phones)] for letters, phones in self.best_path
            ],
            "spelling_log_probability": self.spelling_log_probability,
            "approximate": self.approximate,
            "search_approximate": self.search_approximate,
        }


@dataclass(slots=True)
class _Cell:
    mass: float
    best: float
    previous: _Cell | None = None
    unit: Unit | None = None


class JointScorer:
    """Supported transitions for one cooked spelling, shared across targets.

    With L letters, H reachable histories per offset and U matching units,
    the spelling forward pass costs O(L H U) LM calls and O(L H) states.
    Matching P phones adds at most a factor of P+1. H can grow as vocabulary
    size to the power order-1. Above bigram order, refuse oversized layers
    unless an explicit beam limits the histories expanded at each offset.
    """

    def __init__(
        self,
        letters: list[str],
        index: Mapping[str, Sequence[Unit]],
        lm: MultigramLM,
        expand: Callable[[list[str]], list[str]] | None = None,
        beam: int = 0,
    ) -> None:
        if not lm.is_trained:
            raise RuntimeError("MultigramG2P not trained / loaded")
        self.beam = validate_decode_beam(beam)
        self.lm = lm
        self.length = len(letters)
        self.edges: list[list[tuple[int, Unit, str, _Phones]]] = []
        for i in range(self.length):
            edges = []
            for end, unit, uid in _matching_units(letters, i, index):
                phones = unit[1]
                emission = tuple(expand(list(phones))) if expand else phones
                edges.append((end, unit, uid, emission))
            self.edges.append(edges)

    def _transitions(
        self, i: int, state: _State, target: _Phones | None = None, offset: int = 0
    ) -> Iterator[tuple[int, _State, Unit, _Phones, float]]:
        width = self.lm.order - 1
        history = list(state)
        for end, unit, uid, emission in self.edges[i]:
            if (
                target is not None
                and target[offset : offset + len(emission)] != emission
            ):
                continue
            following = (state + (uid,))[-width:] if width else ()
            yield end, following, unit, emission, self.lm.log_prob_unit_id(uid, history)

    def _check_size(self, count: int) -> None:
        if self.lm.order > 2 and count > _MAX_HISTORIES:
            raise ValueError(
                "too many states for exact multigram scoring; specify a positive beam"
            )

    @cached_property
    def _marginal(self) -> tuple[float | None, dict[int, set[_State]]]:
        """Keep the same histories for numerator and denominator when pruning."""
        beam = self.beam
        layers: list[dict[_State, float]] = [{} for _ in range(self.length + 1)]
        layers[0][()] = 0.0
        kept = {}
        for i in range(self.length):
            layer = layers[i]
            if beam and len(layer) > beam:
                layer = dict(nlargest(beam, layer.items(), key=lambda pair: pair[1]))
                kept[i] = set(layer)
            for state, mass in layer.items():
                for end, following, _, _, weight in self._transitions(i, state):
                    dest = layers[end]
                    dest[following] = add_log_mass(dest.get(following), mass + weight)
                    if not beam:
                        self._check_size(len(dest))
            layers[i].clear()
        total = None
        for state, mass in layers[-1].items():
            total = add_log_mass(total, mass + self.lm.log_end_prob(list(state)))
        return total, kept

    def joint_score(
        self, phones: _Phones, kept: dict[int, set[_State]] | None = None
    ) -> JointScore:
        """Sum only paths consuming both sequences, retaining Viterbi backpointers."""
        layers: list[dict[tuple[int, _State], _Cell]] = [
            {} for _ in range(self.length + 1)
        ]
        layers[0][0, ()] = _Cell(0.0, 0.0)
        for i in range(self.length):
            for (offset, state), cell in layers[i].items():
                if kept and i in kept and state not in kept[i]:
                    continue
                for end, following, unit, emission, weight in self._transitions(
                    i, state, phones, offset
                ):
                    key = offset + len(emission), following
                    dest = layers[end]
                    mass, best = cell.mass + weight, cell.best + weight
                    old = dest.get(key)
                    if old is None:
                        dest[key] = _Cell(mass, best, cell, unit)
                        if kept is None:
                            self._check_size(len(dest))
                    else:
                        old.mass = add_log_mass(old.mass, mass)
                        if best > old.best:
                            old.best, old.previous, old.unit = best, cell, unit
            layers[i].clear()
        total = maximum = None
        last = None
        for (offset, state), cell in layers[-1].items():
            if offset != len(phones):
                continue
            eos = self.lm.log_end_prob(list(state))
            total = add_log_mass(total, cell.mass + eos)
            if maximum is None or cell.best + eos > maximum:
                maximum, last = cell.best + eos, cell
        path = []
        while last is not None and last.unit is not None:
            path.append(last.unit)
            last = last.previous
        return JointScore(total, maximum, tuple(reversed(path)))

    def score(
        self,
        phones: _Phones,
        method: ScoreMethod,
        *,
        search_approximate: bool = False,
    ) -> MultigramScore:
        """Normalize by total spelling mass, preserving finite logs on underflow."""
        marginal, kept = self._marginal
        joint = self.joint_score(phones, kept if self.beam else None)
        log_mass = None
        probability = score = 0.0
        if joint.joint_log_probability is not None and marginal is not None:
            log_mass = min(0.0, joint.joint_log_probability - marginal)
            probability = math.exp(log_mass)
            score = (
                math.exp(log_mass / self.length)
                if method == "geometric" and self.length
                else probability
            )
        return MultigramScore(
            score=score,
            probability=probability,
            log_probability=log_mass,
            positions=self.length,
            phones=phones,
            supported=log_mass is not None,
            method=method,
            joint_log_probability=joint.joint_log_probability,
            best_log_probability=joint.best_log_probability,
            best_path=joint.best_path,
            spelling_log_probability=marginal,
            approximate=bool(self.beam),
            search_approximate=search_approximate,
        )

    def nbest(self, n: int) -> list[MultigramScore]:
        """Merge equivalent prefixes per history, then rescore distinct finalists.

        Keep at least 32 prefixes per state to allow lower-ranked paths to
        contribute to the same final string. Truncation can affect membership
        but never limits the paths used to score a selected string.
        """
        validate_nbest_count(n)
        marginal, kept = self._marginal
        if marginal is None:
            return []
        limit = max(32, n)
        truncated = False
        layers: list[dict[_State, dict[_Phones, float]]] = [
            {} for _ in range(self.length + 1)
        ]
        layers[0][()] = {(): 0.0}
        for i in range(self.length):
            for state, prefixes in layers[i].items():
                if i in kept and state not in kept[i]:
                    continue
                if len(prefixes) > limit:
                    truncated = True
                    prefixes = dict(
                        nlargest(limit, prefixes.items(), key=lambda pair: pair[1])
                    )
                for end, following, _, emission, weight in self._transitions(i, state):
                    dest = layers[end].setdefault(following, {})
                    for prefix, mass in prefixes.items():
                        key = prefix + emission
                        dest[key] = add_log_mass(dest.get(key), mass + weight)
            layers[i].clear()
        totals: dict[_Phones, float] = {}
        for state, strings in layers[-1].items():
            eos = self.lm.log_end_prob(list(state))
            for phones, mass in strings.items():
                totals[phones] = add_log_mass(totals.get(phones), mass + eos)
        results = [
            self.score(
                phones, "geometric", search_approximate=truncated or bool(self.beam)
            )
            for phones in nlargest(n, totals, key=totals.__getitem__)
        ]
        return sorted(
            results, key=lambda item: item.joint_log_probability, reverse=True
        )
