"""
n:m grapheme-to-phoneme: joint multigram EM + unit n-gram Viterbi decode.

Training:
    1. Joint-multigram EM learns unit distribution ``q``.
    2. Viterbi-align training pairs into unit sequences.
    3. N-gram LM over units for inference.

Inference:
    Joint Viterbi maximizes the complete unit-LM sequence probability.
    Alignment ``q`` supplies candidate units without another probability factor.

References:
    Bisani, M. & Ney, H. (2008). "Joint-sequence models for
    grapheme-to-phoneme conversion." Speech Communication 50:434-451.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..constants import (
    DEFAULT_MULTIGRAM_MIN_UNIT_MASS,
    DEFAULT_NBEST_COUNT,
    DICT_ENCODING,
    EPSILON,
    FILE_ENCODING,
)
from ..lexicon import parse_dict_line
from ..pronunciation_scoring import validate_score_method
from ..utils.io import is_dict_comment
from ..utils.logging_config import get_logger
from .joint_decode import (
    _decode_prepared,
    _index_units,
    joint_decode,
    validate_decode_beam,
)
from .joint_score import JointScore, JointScorer, MultigramScore
from .multigram_align import MultigramAligner, Unit
from .multigram_lm import (
    LETTER_JOIN,
    PHONE_JOIN,
    MultigramLM,
    encode_phones,
    encode_unit_letters,
    unit_id,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from .vectorizer import Vectorizer

SILENT_TARGET = EPSILON


def decode_phones(target: str) -> list[str]:
    """Inverse of ``encode_phones``: target string back to phone list."""
    if target == SILENT_TARGET or not target:
        return []
    return target.split(PHONE_JOIN)


class MultigramG2P:
    """n:m G2P: EM unit model + unit n-gram LM + joint Viterbi decode."""

    model_type = "multigram"
    VERSION = "7"
    SCORING = "unit-lm-with-eos"

    def __init__(
        self,
        max_letter_span: int = 3,
        max_phone_span: int = 2,
        min_phone_span: int = 0,
        em_max_iterations: int = 15,
        em_convergence_threshold: float = 1e-4,
        lm_order: int = 2,
        decode_beam: int = 0,
        verbose: bool = False,
        parallel_align: bool = False,
        parallel_viterbi: bool = False,
        num_workers: int | None = None,
        min_unit_mass: float = DEFAULT_MULTIGRAM_MIN_UNIT_MASS,
        preprocessor: Vectorizer | None = None,
    ) -> None:
        self.aligner = MultigramAligner(
            max_letter_span=max_letter_span,
            max_phone_span=max_phone_span,
            min_phone_span=min_phone_span,
            max_iterations=em_max_iterations,
            convergence_threshold=em_convergence_threshold,
            verbose=verbose,
            parallel=parallel_align,
            num_workers=num_workers,
            min_unit_mass=min_unit_mass,
        )
        self.lm = MultigramLM(order=lm_order)
        self.verbose = verbose
        self.parallel_viterbi = parallel_viterbi
        self.decode_beam = validate_decode_beam(decode_beam)
        self._max_l = max_letter_span
        self.use_dict_fallback = False
        self.exceptions: dict[str, list[str]] = {}
        self.locale: str | None = None
        self.phoneset_name: str | None = None
        self.preprocessor: Vectorizer | None = None
        if preprocessor is not None:
            self.set_preprocessor(preprocessor)

    def set_preprocessor(self, vectorizer: Vectorizer) -> None:
        """Attach the Vectorizer whose raw-word cooking was used for training."""
        self.preprocessor = vectorizer
        self.locale = vectorizer.locale
        self.phoneset_name = vectorizer.phoneset_name

    # ----------- training

    def _load_dict(self, path: str | Path) -> list[tuple[list[str], list[str]]]:
        out: list[tuple[list[str], list[str]]] = []
        with open(path, encoding=DICT_ENCODING) as f:
            for line in f:
                if is_dict_comment(line):
                    continue
                parsed = parse_dict_line(line)
                if not parsed:
                    continue
                word, phones = parsed
                if not word or not phones:
                    continue
                if self.preprocessor is not None:
                    letters = self.preprocessor.cook_letters(word, g2p=True)
                    cooked_phones = self.preprocessor.cook_phones(list(phones))
                else:
                    letters = list(word.lower())
                    cooked_phones = list(phones)
                out.append((letters, cooked_phones))
        if self.verbose:
            logger.info("MultigramG2P: loaded %d entries from %s", len(out), path)
        return out

    def train_from_pairs(
        self, pairs: list[tuple[list[str], list[str]]]
    ) -> dict[str, Any]:
        """Train EM and the unit n-gram LM."""
        if not pairs:
            raise ValueError("empty lexicon")

        if self.verbose:
            logger.info("MultigramG2P: fitting EM aligner...")
        t_em = time()
        self.aligner.fit(pairs)
        if self.verbose:
            logger.info("MultigramG2P: EM fit done in %.1fs", time() - t_em)

        if self.verbose:
            logger.info(
                "MultigramG2P: Viterbi-aligning %d entries (parallel=%s)",
                len(pairs),
                self.parallel_viterbi,
            )
        t_vit = time()
        units_list = self.aligner.viterbi_batch(pairs, parallel=self.parallel_viterbi)
        if self.verbose:
            logger.info("MultigramG2P: Viterbi done in %.1fs", time() - t_vit)

        aligned_units = [u for u in units_list if u is not None]
        if self.verbose:
            logger.info(
                "MultigramG2P: training unit LM (order=%d) on %d paths",
                self.lm.order,
                len(aligned_units),
            )
        t_lm = time()
        self.lm.train(aligned_units, vocabulary=self.aligner.q)
        if self.verbose:
            logger.info(
                "MultigramG2P: LM done in %.1fs (%d vocab)",
                time() - t_lm,
                self.lm.vocab_size,
            )

        return {
            "lm_vocab": self.lm.vocab_size,
            "aligned_entries": len(aligned_units),
            "skipped_entries": len(units_list) - len(aligned_units),
        }

    def train_from_dict(self, path: str | Path) -> dict[str, Any]:
        return self.train_from_pairs(self._load_dict(path))

    # ----------- inference

    def _lookup_exception(self, word: str) -> list[str] | None:
        if not self.use_dict_fallback:
            return None
        return self.exceptions.get(word.lower())

    def pronounce_letters(
        self, letters: list[str], *, word: str | None = None
    ) -> list[str]:
        """Predict phones for a pre-cooked letter-token sequence."""
        if word is not None:
            exception = self._lookup_exception(word)
            if exception is not None:
                return list(exception)
        if not self.lm.is_trained:
            raise RuntimeError("MultigramG2P not trained / loaded")
        if not letters:
            return []
        phones = joint_decode(
            letters,
            self.aligner.q,
            self.lm,
            self._max_l,
            beam=self.decode_beam,
        )
        return phones if phones is not None else []

    def pronounce(self, word: str) -> list[str]:
        """Predict phones for a raw word using saved training preprocessing.

        Use :meth:`pronounce_letters` for an explicitly pre-cooked token
        sequence. Models without a preprocessor use lowercase characters.
        """
        return self.pronounce_letters(self._letters(word), word=word)

    def _letters(self, word: str) -> list[str]:
        return (
            self.preprocessor.cook_letters(word, g2p=True)
            if self.preprocessor is not None
            else list(word.lower())
        )

    def prepare_scorer(self, *, beam: int = 0) -> MultigramScorer:
        """Index the current units for a batch. Keep the model fixed during use."""
        return MultigramScorer(self, beam)

    def joint_score(self, word: str, phones: list[str]) -> JointScore:
        """Score only the supplied pair, without computing the spelling marginal."""
        scorer = self.prepare_scorer()
        return scorer.for_word(word).joint_score(scorer.target(phones))

    def score_pronunciation_details(
        self, word: str, phones: list[str], method: str = "geometric", *, beam: int = 0
    ) -> MultigramScore:
        """Score the conditional phone probability without exception lookup.

        The spelling marginal takes O(L H U) LM calls for L cooked letters,
        H histories per position and U matching units. Histories can grow
        exponentially with LM order. Oversized higher-order layers raise
        ValueError unless a positive beam explicitly requests approximation.
        The saved one-best decode beam does not change scoring defaults.
        """
        return self.prepare_scorer(beam=beam).score_pronunciation_details(
            word, phones, method
        )

    def score_pronunciation(
        self, word: str, phones: list[str], method: str = "geometric", *, beam: int = 0
    ) -> float:
        """Return geometric compatibility or full conditional mass (product)."""
        return self.score_pronunciation_details(word, phones, method, beam=beam).score

    def pronounce_nbest(
        self, word: str, n: int = DEFAULT_NBEST_COUNT, *, beam: int = 0
    ) -> list[MultigramScore]:
        """Rank distinct phone strings by conditional mass, ignoring exceptions."""
        return self.prepare_scorer(beam=beam).pronounce_nbest(word, n)

    def prepare_predictor(self) -> MultigramPredictor:
        """Snapshot this model once for repeated prediction.

        The returned predictor owns its language model, candidates, preprocessing,
        exceptions, and beam. Later mutation or retraining of this model does not
        change it; call this method again to prepare a refreshed snapshot.
        Preparation takes additional time and memory that grow with model size,
        once per predictor, rather than once per word.
        """
        if not self.lm.is_trained:
            raise RuntimeError("MultigramG2P not trained / loaded")
        beam = validate_decode_beam(self.decode_beam)
        preprocessor = None
        if self.preprocessor is not None:
            from .vectorizer import Vectorizer

            preprocessor = Vectorizer(
                locale=self.preprocessor.locale,
                phoneset_name=self.phoneset_name or "ipa",
                letter_preprocessing=self.preprocessor.export_letter_preprocessing(),
            )
            preprocessor.policy_locale = self.preprocessor.policy_locale
        index = _index_units(self.aligner.q, self._max_l)
        return MultigramPredictor(
            MappingProxyType({letter: tuple(units) for letter, units in index.items()}),
            MappingProxyType(
                {unit: unit_id(unit) for units in index.values() for unit in units}
            ),
            MultigramLM.from_dict(self.lm.to_dict()),
            beam,
            preprocessor,
            MappingProxyType(
                {word: tuple(phones) for word, phones in self.exceptions.items()}
                if self.use_dict_fallback
                else {}
            ),
        )

    # ----------- save/load

    @staticmethod
    def export_paths(path: str | Path) -> tuple[Path, Path]:
        """Return the unit and language-model sidecars written for a stem."""
        path = Path(path)
        return (
            path.with_suffix(path.suffix + ".units.json"),
            path.with_suffix(path.suffix + ".lm.json"),
        )

    def export(self, path: str | Path) -> None:
        if not self.lm.is_trained:
            raise RuntimeError("nothing to export — train first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        units_path, lm_path = self.export_paths(path)

        units_serialised = [
            [list(letters), list(phones), prob]
            for (letters, phones), prob in self.aligner.q.items()
        ]
        meta = {
            "version": self.VERSION,
            "scoring": self.SCORING,
            "max_letter_span": self._max_l,
            "max_phone_span": self.aligner.max_p,
            "min_phone_span": self.aligner.min_p,
            "lm_order": self.lm.order,
            "decode_beam": self.decode_beam,
            "units": units_serialised,
            "lm_path": lm_path.name,
            "use_dict_fallback": self.use_dict_fallback,
            "exceptions": self.exceptions if self.use_dict_fallback else {},
        }
        if self.locale:
            meta["locale"] = self.locale
        if self.phoneset_name:
            meta["phoneset_name"] = self.phoneset_name
        if self.preprocessor is not None:
            meta["remove_stress"] = self.preprocessor.remove_stress
            meta["letter_preprocessing"] = (
                self.preprocessor.export_letter_preprocessing()
            )
            meta["policy_locale"] = self.preprocessor.policy_locale
        lm_path.write_text(
            json.dumps(self.lm.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding=FILE_ENCODING,
        )
        units_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding=FILE_ENCODING,
        )

    @classmethod
    def load(cls, path: str | Path) -> MultigramG2P:
        model, _ = cls._load_with_lm_path(Path(path))
        return model

    @classmethod
    def _load_with_lm_path(cls, path: Path) -> tuple[MultigramG2P, Path]:
        """Return the actual LM input for output alias checks."""
        units_path = path.with_suffix(path.suffix + ".units.json")
        meta = json.loads(units_path.read_text(encoding=FILE_ENCODING))
        if not isinstance(meta, dict) or meta.get("version") != cls.VERSION:
            raise ValueError(
                "unsupported multigram model version; retrain and export "
                f"with MultigramG2P v{cls.VERSION}"
            )
        if meta.get("scoring") != cls.SCORING:
            raise ValueError(
                "unsupported multigram decoding objective; retrain and export"
            )
        inst = cls(
            max_letter_span=meta["max_letter_span"],
            max_phone_span=meta["max_phone_span"],
            min_phone_span=meta["min_phone_span"],
            lm_order=meta.get("lm_order"),
            decode_beam=meta.get("decode_beam", 0),
        )
        inst.aligner.q = {(tuple(L), tuple(P)): prob for (L, P, prob) in meta["units"]}
        marg: dict[tuple[str, ...], float] = defaultdict(float)
        for (L, _P), prob in inst.aligner.q.items():
            marg[L] += prob
        inst.aligner._letter_marginal = marg

        lm_path = path.parent / meta["lm_path"]
        inst.lm = MultigramLM.from_dict(
            json.loads(lm_path.read_text(encoding=FILE_ENCODING))
        )
        if inst.lm.order != meta["lm_order"]:
            raise ValueError("multigram model and LM orders differ")
        if any(not inst.lm.supports_unit(unit) for unit in inst.aligner.q):
            raise ValueError(
                "multigram decoder units are outside the LM prediction vocabulary"
            )
        if meta.get("use_dict_fallback"):
            inst.use_dict_fallback = True
            inst.exceptions = {
                str(k): list(v) for k, v in meta.get("exceptions", {}).items()
            }
        inst.locale = meta.get("locale")
        inst.phoneset_name = meta.get("phoneset_name")
        if "letter_preprocessing" in meta:
            snapshot = meta["letter_preprocessing"]
            if not isinstance(snapshot, dict):
                raise ValueError("malformed letter_preprocessing metadata")
            from .vectorizer import Vectorizer

            remove_stress = meta.get("remove_stress", False)
            if type(remove_stress) is not bool:
                raise ValueError("malformed remove_stress metadata")
            vectorizer = Vectorizer(
                remove_stress=remove_stress,
                locale=inst.locale,
                phoneset_name=inst.phoneset_name or "ipa",
                letter_preprocessing=snapshot,
            )
            policy_locale = meta.get("policy_locale")
            if policy_locale is not None and not isinstance(policy_locale, str):
                raise ValueError("malformed policy_locale metadata")
            vectorizer.policy_locale = policy_locale
            inst.set_preprocessor(vectorizer)
        return inst, lm_path


class MultigramScorer:
    """Reusable scoring index for a fixed model, caching one spelling at a time."""

    model_type = "multigram"

    def __init__(self, model: MultigramG2P, beam: int) -> None:
        self.model = model
        self.beam = validate_decode_beam(beam)
        self.approximate = bool(beam)
        self.index = _index_units(model.aligner.q, model._max_l)
        self._last: tuple[str, JointScorer] | None = None

    def for_word(self, word: str) -> JointScorer:
        """Reuse spelling transitions and marginal for adjacent variants."""
        cached = self._last
        if cached is not None and cached[0] == word:
            return cached[1]
        vec = self.model.preprocessor
        scorer = JointScorer(
            self.model._letters(word),
            self.index,
            self.model.lm,
            vec.uncook if vec else None,
            self.beam,
        )
        self._last = word, scorer
        return scorer

    def target(self, phones: list[str]) -> tuple[str, ...]:
        """Compare public tokens, expanding joined phones on both sides."""
        vec = self.model.preprocessor
        if vec is None:
            return tuple(phones)
        return tuple(vec.uncook(vec.cook_phones(vec.uncook(phones))))

    def score_pronunciation_details(
        self, word: str, phones: list[str], method: str = "geometric"
    ) -> MultigramScore:
        selected = validate_score_method(method)
        return self.for_word(word).score(self.target(phones), selected)

    def pronounce_nbest(
        self, word: str, n: int = DEFAULT_NBEST_COUNT
    ) -> list[MultigramScore]:
        """Rank distinct strings using the prepared unit index."""
        return self.for_word(word).nbest(n)


@dataclass(frozen=True, slots=True, repr=False)
class MultigramPredictor:
    """Reusable prediction snapshot created by MultigramG2P.prepare_predictor.

    No mutable model state is exposed. Prepare a new instance after changing the
    source model when those changes should affect predictions.
    """

    _index: Mapping[str, tuple[Unit, ...]]
    _unit_ids: Mapping[Unit, str]
    _lm: MultigramLM
    _beam: int
    _preprocessor: Vectorizer | None
    _exceptions: Mapping[str, tuple[str, ...]]

    def pronounce_letters(
        self, letters: list[str], *, word: str | None = None
    ) -> list[str]:
        """Predict phones from already cooked letter tokens."""
        if word is not None:
            exception = self._exceptions.get(word.lower())
            if exception is not None:
                return list(exception)
        result = _decode_prepared(
            letters, self._index, self._lm, self._beam, self._unit_ids
        )
        return result if result is not None else []

    def pronounce(self, word: str) -> list[str]:
        """Predict a raw word using the snapshot's saved preprocessing."""
        letters = (
            self._preprocessor.cook_letters(word, g2p=True)
            if self._preprocessor is not None
            else list(word.lower())
        )
        return self.pronounce_letters(letters, word=word)


__all__ = [
    "MultigramG2P",
    "MultigramPredictor",
    "MultigramScorer",
    "encode_unit_letters",
    "encode_phones",
    "decode_phones",
    "LETTER_JOIN",
    "PHONE_JOIN",
]
