import itertools
import random
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from preprocessing import duplicates
from preprocessing.contracts import ImageRecord


def record(index, bits=0):
    return ImageRecord(
        f"{index:03}",
        "dataset",
        f"images/{index}.png",
        None,
        (),
        "missing",
        32,
        24,
        "readable",
        f"{index:064x}",
        f"{bits:016x}",
    )


def test_omitted_threshold_is_sha_only(monkeypatch):
    def unexpected():
        raise AssertionError("SHA-only comparison must not require pHash dependencies")

    monkeypatch.setattr(duplicates, "phash_profile", unexpected)
    a = record(1)
    images = [a, replace(record(2), image_hash=a.image_hash), record(3)]
    result, issues = duplicates.find_candidates(Path("unused"), images)
    assert [(r.left_image_id, r.right_image_id, r.method, r.distance) for r in result] == [
        ("001", "002", "sha256", None)
    ]
    assert not issues
    assert duplicates.find_candidates(Path("unused"), images, None) == (result, issues)


def test_threshold_adds_perceptual_candidates_for_different_bytes():
    a, b, c = record(1), record(2), record(3)
    b = replace(b, image_hash=a.image_hash)
    result, _ = duplicates.find_candidates(Path("unused"), [a, b, c], 0)
    assert any(r.method == "sha256" for r in result)
    assert any(r.method == "phash" and r.right_image_id == c.image_id for r in result)
    assert all(r.distance == 0 for r in result if r.method == "phash")


@pytest.mark.parametrize("radius", [-1, 65, True, False, 1.0, "2", [], {}, float("nan")])
def test_invalid_threshold_rejected_even_for_empty_selection(radius):
    with pytest.raises(ValueError, match="pHash distance"):
        duplicates.find_candidates(Path("unused"), [], radius)


@pytest.mark.parametrize("radius", [0, 1, 2, 4, 32, 63, 64])
def test_hamming_search_matches_exhaustive_pairs(radius):
    rng = random.Random(37)
    bits = [0, 1, 3, 7, (1 << 64) - 1] + [rng.getrandbits(64) for _ in range(50)]
    images = [record(index, value) for index, value in enumerate(bits)]
    result, issues = duplicates.find_candidates(Path("unused"), list(reversed(images)), radius)
    actual = [(r.left_image_id, r.right_image_id, r.distance) for r in result]
    expected = [
        (f"{a:03}", f"{b:03}", (bits[a] ^ bits[b]).bit_count())
        for a, b in itertools.combinations(range(len(bits)), 2)
        if (bits[a] ^ bits[b]).bit_count() <= radius
    ]
    assert sorted(actual) == expected
    assert not issues
    assert len(actual) == len(set(actual))
    assert all(left < right for left, right, _ in actual)


def test_fixed_profile_and_real_image_hashing(tmp_path):
    (tmp_path / "images").mkdir()
    path = tmp_path / "images/1.png"
    Image.new("RGBA", (32, 24), (255, 0, 0, 0)).save(path)
    before = path.read_bytes()
    images, issues = duplicates.compute_perceptual_hashes(tmp_path, [record(1)])
    assert not issues
    assert len(images[0].perceptual_hash) == 16
    assert path.read_bytes() == before
    assert duplicates.phash_profile()["bits"] == 64


def test_candidate_cap_fails_without_truncating():
    with pytest.raises(ValueError, match="limit"):
        duplicates.find_candidates(
            Path("unused"), [record(1), record(2), record(3)], 0, max_candidates=1
        )
