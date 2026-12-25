"""Complete joint paths and conditional pronunciation probabilities."""

import json
import math
from itertools import product

import pytest

from phonebox import MultigramG2P, train_multigram
from phonebox.cli.main import main
from phonebox.core.multigram_align import Unit

SINGLE: Unit = (("a",), ("X",))
DOUBLE: Unit = (("a", "a"), ("X", "X"))
OTHER: Unit = (("a", "a"), ("Y",))


def ambiguous_model():
    model = MultigramG2P()
    model.aligner.q = {SINGLE: 0.8, DOUBLE: 0.1, OTHER: 0.1}
    model.lm.add_k = 1.0
    model.lm.train([[SINGLE, SINGLE]] * 4 + [[DOUBLE]] * 3 + [[OTHER]] * 4)
    return model


def test_joint_sums_both_segmentations_with_eos():
    model = ambiguous_model()
    result = model.score_pronunciation_details("aa", ["X", "X"])
    direct = (4 / 15) * (4 / 7)
    split = (5 / 15) * (5 / 12) ** 2
    other = (5 / 15) * (5 / 8)
    assert result.joint_log_probability == pytest.approx(math.log(direct + split))
    assert result.best_path == (DOUBLE,)
    assert result.best_log_probability == pytest.approx(math.log(direct))
    assert result.joint_log_probability > result.best_log_probability
    assert result.spelling_log_probability == pytest.approx(
        math.log(direct + split + other)
    )
    assert result.probability == pytest.approx(
        (direct + split) / (direct + split + other)
    )
    assert result.score == pytest.approx(math.sqrt(result.probability))
    assert model.score_pronunciation("aa", ["X", "X"], "product") == result.probability
    assert result.to_dict()["model_type"] == "multigram"


def test_best_path_and_most_probable_string_differ():
    model = ambiguous_model()
    # One-best maximizes a single path. The most probable string can differ
    # because the two paths emitting X X together outweigh the path emitting Y.
    assert model.pronounce("aa") == ["Y"]
    alternatives = model.pronounce_nbest("aa", n=3)
    assert [item.phones for item in alternatives] == [("X", "X"), ("Y",)]
    assert alternatives[0].log_probability > alternatives[1].log_probability
    assert alternatives[0].best_log_probability < alternatives[1].best_log_probability
    assert model.pronounce_nbest("aa", 1) == alternatives[:1]
    for item in alternatives:
        assert item == model.score_pronunciation_details("aa", list(item.phones))


@pytest.mark.parametrize("order", [1, 2, 3, 8])
def test_exhaustive_marginal_and_ranking(order):
    model = MultigramG2P(
        max_letter_span=2, max_phone_span=1, lm_order=order, em_max_iterations=2
    )
    model.train_from_pairs([(list("ab"), list(p)) for p in ("XY", "XX", "X", "Y")])
    scores = [
        model.score_pronunciation_details("ab", list(phones))
        for size in range(3)
        for phones in product("XY", repeat=size)
    ]
    supported = [item for item in scores if item.supported]
    marginal = supported[0].spelling_log_probability
    assert math.fsum(item.probability for item in scores) == pytest.approx(1)
    assert math.fsum(
        math.exp(item.joint_log_probability) for item in supported
    ) == pytest.approx(math.exp(marginal))
    # One-best is the best path, which need not give the most probable string.
    prediction = model.score_pronunciation_details("ab", model.pronounce("ab"))
    assert prediction.best_log_probability == max(
        item.best_log_probability for item in supported
    )
    assert prediction.probability <= 1
    for item in supported:
        assert prediction.probability + 1e-14 >= math.exp(
            item.best_log_probability - marginal
        )
    ranked = model.pronounce_nbest("ab", n=10)
    assert {item.phones for item in ranked} == {item.phones for item in supported}
    assert [item.log_probability for item in ranked] == sorted(
        (item.log_probability for item in supported), reverse=True
    )
    assert model.pronounce_nbest("ab", 1)[0].probability == max(
        item.probability for item in supported
    )


def test_unsupported_and_underflow():
    model = ambiguous_model()
    for word, phones in (("aa", ["X"]), ("b", ["X"]), ("aa", ["Y", "X"])):
        result = model.score_pronunciation_details(word, phones)
        assert not result.supported and result.score == result.probability == 0
        assert (
            result.log_probability
            is result.joint_log_probability
            is result.best_log_probability
            is None
        )
        json.dumps(result.to_dict(), allow_nan=False)
    model = MultigramG2P(max_letter_span=1, max_phone_span=1, min_phone_span=1)
    model.train_from_pairs([(["a"], ["X"]), (["a"], ["Y"])])
    result = model.score_pronunciation_details("a" * 1200, ["X"] * 1200)
    assert result.supported and result.probability == 0
    assert math.isfinite(result.log_probability) and result.score > 0


@pytest.mark.parametrize("remove_stress", [False, True])
def test_saved_stress_and_exact_round_trip(tmp_path, remove_stress):
    source = tmp_path / "words.dict"
    source.write_text("be B IY1\nbe(2) B IY0\n")
    stem = tmp_path / "model"
    model = train_multigram(
        source,
        locale="en",
        phoneset="cmu",
        remove_stress=remove_stress,
        output=stem,
        em_iterations=2,
    ).model
    loaded = MultigramG2P.load(stem)
    stressed = model.score_pronunciation_details("BE", ["B", "IY1"])
    assert stressed.supported
    assert loaded.score_pronunciation_details("BE", ["B", "IY1"]) == stressed
    bare = loaded.score_pronunciation_details("be", ["B", "IY"])
    assert (bare.probability == stressed.probability) == remove_stress
    assert model.pronounce_nbest("be") == loaded.pronounce_nbest("be")


def test_cli_multigram_scoring(tmp_path, capsys):
    model = ambiguous_model()
    stem = tmp_path / "model"
    model.export(stem)
    candidates = tmp_path / "words.jsonl"
    candidates.write_text(json.dumps({"word": "aa", "prons": ["X X", "Y", "Z"]}))
    args = ["score-prons", str(candidates), "-m", str(stem), "--method", "product"]
    assert main(args) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["model_type"] == "multigram"
    assert row["prons"]["X X"] > row["prons"]["Y"] > row["prons"]["Z"] == 0
    assert sum(row["prons"].values()) == pytest.approx(1)
    assert main(["pronounce", "aa", "-m", str(stem), "--nbest", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("aa\tX X\t")
    for sidecar in model.export_paths(stem):
        before = sidecar.read_bytes()
        assert main([*args, "-o", str(sidecar)]) == 2
        assert sidecar.read_bytes() == before
    units, lm = model.export_paths(stem)
    actual = lm.rename(tmp_path / "counts.json")
    metadata = json.loads(units.read_text())
    metadata["lm_path"] = actual.name
    units.write_text(json.dumps(metadata))
    before = actual.read_bytes()
    assert main([*args, "-o", str(actual)]) == 2
    assert actual.read_bytes() == before


def test_minimum_length_for_low_scores(tmp_path, capsys):
    source = tmp_path / "scores.jsonl"
    source.write_text('{"word":"of","prons":{"AH V":0.01}}\n')
    args = ["find-suspicious", str(source), "--low", "0.1"]
    assert main(args) == 0
    assert "of (max=" not in capsys.readouterr().out
    assert main([*args, "--min-len", "2"]) == 0
    assert "of (max=" in capsys.readouterr().out


def test_explicit_beam_and_higher_order_limit(monkeypatch):
    model = MultigramG2P(
        max_letter_span=1, min_phone_span=1, max_phone_span=1, lm_order=4, decode_beam=1
    )
    model.train_from_pairs([(["a"], ["X"]), (["a"], ["Y"])])
    exact = model.score_pronunciation_details("aaa", list("XXX"))
    assert not exact.approximate
    monkeypatch.setattr("phonebox.core.joint_score._MAX_HISTORIES", 2)
    with pytest.raises(ValueError, match="positive beam"):
        model.score_pronunciation_details("aaa", list("XXX"))
    assert (
        model.joint_score("aaa", list("XXX")).joint_log_probability
        == exact.joint_log_probability
    )
    pruned = model.pronounce_nbest("aaa", n=8, beam=1)
    assert len(pruned) == 2
    assert sum(item.probability for item in pruned) == pytest.approx(1)
    for item in pruned:
        assert item.approximate and item.search_approximate
        assert item.probability == model.score_pronunciation(
            "aaa", list(item.phones), "product", beam=1
        )
    with pytest.raises(ValueError, match="beam"):
        model.score_pronunciation_details("a", ["X"], beam=-1)


def test_nbest_prefix_truncation_keeps_exact_scores():
    model = MultigramG2P(
        max_letter_span=1, max_phone_span=1, min_phone_span=1, lm_order=1
    )
    model.train_from_pairs([(["a"], ["X"]), (["a"], ["Y"])])
    for item in model.pronounce_nbest("a" * 7, n=2):
        assert item.search_approximate and not item.approximate
        assert item.probability == pytest.approx(1 / 128)


def test_silent_units_and_exceptions():
    model = MultigramG2P()
    silent = (("a",), ())
    model.aligner.q = {silent: 0.5, SINGLE: 0.5}
    model.lm.train([[SINGLE, silent], [silent, SINGLE]])
    model.use_dict_fallback = True
    model.exceptions["aa"] = ["Z"]
    assert model.pronounce("aa") == ["Z"]
    assert not model.score_pronunciation_details("aa", ["Z"]).supported
    assert model.score_pronunciation_details("aa", []).supported
    result = model.joint_score("aa", ["X"])
    assert result.joint_log_probability == pytest.approx(
        result.best_log_probability + math.log(2)
    )
    assert {item.phones for item in model.pronounce_nbest("aa", n=4)} == {
        (),
        ("X",),
        ("X", "X"),
    }
