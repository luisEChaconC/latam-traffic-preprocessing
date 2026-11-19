import hashlib
import itertools
import random
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from PIL import Image

from preprocessing.canonical import read_annotations
from preprocessing.configuration import load_datasets
from preprocessing.contracts import (
    Annotation,
    AnnotationObservation,
    DatasetSpec,
    DuplicateCandidate,
    DuplicateDecision,
    FormattingChange,
    ImageDecision,
    ImageRecord,
    Issue,
    MappingAction,
    ReviewItem,
    SourceFile,
)
from preprocessing.duplicates import compute_perceptual_hashes, find_candidates, resolve_candidates
from preprocessing.inspection import inspect_images
from preprocessing.manifest import build_manifest
from preprocessing.runner import run_inventory
from preprocessing.sources import freeze_sources
from preprocessing.storage import read_records, write_json, write_records
from preprocessing.utils import stable_id
from preprocessing.validation import validate_annotations


def image_record(name, **kwargs):
    record = ImageRecord(
        name, "d", f"d/images/{name}.png", "train", (), "missing", 20, 10, "readable", "a" * 64
    )

    return replace(record, **kwargs)


def fixture_dataset(tmp_path):
    root = tmp_path / "raw"
    (root / "d/images").mkdir(parents=True)
    (root / "d/labels").mkdir()
    Image.new("RGB", (20, 10), "red").save(root / "d/images/a.png")
    (root / "d/images/b.png").write_bytes((root / "d/images/a.png").read_bytes())
    (root / "d/labels/a.txt").write_text("0 0.5 0.5 0.4 0.4\n0 nan 0.5 0.1 0.1\nbroken\n")
    (root / "d/labels/b.txt").write_text("  \n")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "datasets": [
                    {
                        "dataset_id": "d",
                        "root": "d",
                        "images_dir": "images",
                        "labels_dir": "labels",
                        "classes": {"0": "source_vehicle"},
                    }
                ],
            }
        )
    )

    return root, config


def test_pipeline_round_trip_preservation_and_resume(tmp_path):
    root, config = fixture_dataset(tmp_path)
    original = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "output"
    run = run_inventory(root, config, output, chunk_size=1, progress=False)

    assert run["state"] == "complete" and run["images"] == 2 and run["annotations"] == 2
    assert run["source_bytes_preserved"]
    assert {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()} == original
    rows = list(read_records(output / "result/annotations_canonical.parquet", Annotation))
    assert rows[0].bbox_xyxy == (6.0, 3.0, 14.0, 7.0)
    assert rows[0].mapping_action == MappingAction.UNMAPPED
    observations = list(read_records(output / "result/observations.parquet", AnnotationObservation))
    assert sorted((row.parse_state, row.label_state, row.record_count) for row in observations) == [
        ("invalid", "nonempty", None),
        ("parsed", "empty", 0),
    ]
    candidates = list(
        read_records(output / "result/duplicate_candidates.parquet", DuplicateCandidate)
    )
    assert {row.method for row in candidates} == {"sha256", "phash"}
    holds = list(read_records(output / "result/image_decisions.parquet", ImageDecision))
    assert len(holds) == 2 and {row.action for row in holds} == {"hold"}
    signatures = {str(p): p.stat().st_mtime_ns for p in output.rglob("*.parquet")}
    repeated = run_inventory(root, config, output, resume=True, chunk_size=1, progress=False)
    assert repeated == run
    assert signatures == {str(p): p.stat().st_mtime_ns for p in output.rglob("*.parquet")}
    assert (output / ".inventory.lock").exists()


def test_resume_after_interruption_reuses_completed_chunks(tmp_path, monkeypatch):
    import preprocessing.runner as runner

    root, config = fixture_dataset(tmp_path)
    output = tmp_path / "output"
    original = runner.inspect_images
    calls = []

    def interrupt(root, inventory):
        calls.append(inventory.images[0].image_id)

        if len(calls) == 2:
            raise KeyboardInterrupt

        return original(root, inventory)

    monkeypatch.setattr(runner, "inspect_images", interrupt)

    with pytest.raises(KeyboardInterrupt):
        run_inventory(root, config, output, chunk_size=1, progress=False)

    checkpoint = output / "checkpoints/d/images-00000000/images.parquet"
    timestamp = checkpoint.stat().st_mtime_ns
    monkeypatch.setattr(runner, "inspect_images", original)
    run_inventory(root, config, output, resume=True, chunk_size=1, progress=False)
    assert checkpoint.stat().st_mtime_ns == timestamp
    assert (output / "run.json").exists()


def test_resume_rejects_changed_sources_and_options(tmp_path):
    root, config = fixture_dataset(tmp_path)
    output = tmp_path / "output"
    run_inventory(root, config, output, progress=False)

    with pytest.raises(ValueError, match="changed"):
        run_inventory(root, config, output, resume=True, max_phash_distance=3, progress=False)

    (root / "d/labels/a.txt").write_text("changed")

    with pytest.raises(ValueError, match="changed"):
        run_inventory(root, config, output, resume=True, progress=False)


def test_corrupt_checkpoint_fails_without_overwrite(tmp_path):
    root, config = fixture_dataset(tmp_path)
    output = tmp_path / "output"
    run_inventory(root, config, output, progress=False)
    checkpoint = output / "checkpoints/d/sources/files.parquet"
    checkpoint.write_bytes(b"truncated")

    with pytest.raises(ValueError, match="Corrupt"):
        run_inventory(root, config, output, resume=True, progress=False)

    assert checkpoint.read_bytes() == b"truncated"


def test_unsafe_label_is_per_image_defect(tmp_path):
    root, config = fixture_dataset(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("0 0.5 0.5 0.2 0.2")
    (root / "d/labels/a.txt").unlink()
    (root / "d/labels/a.txt").symlink_to(outside)
    spec = load_datasets(config)[0].spec
    manifest = inspect_images(root, build_manifest(spec, freeze_sources(root, spec)))
    canonical = read_annotations(root, spec, manifest.images)
    assert "unreadable_annotation" in {row.code for row in canonical.issues}
    assert any(row.label_state == "empty" for row in canonical.observations)
    assert outside.read_text() == "0 0.5 0.5 0.2 0.2"


def test_pilot_findings_only_reference_selected_images(tmp_path):
    root, config = fixture_dataset(tmp_path)
    (root / "d/labels/a.txt").unlink()
    (root / "d/labels/b.txt").unlink()
    output = tmp_path / "output"
    run_inventory(root, config, output, limit=1, progress=False)
    images = list(read_records(output / "result/master_manifest.parquet", ImageRecord))
    findings = list(read_records(output / "result/issues.parquet", Issue))
    assert all(row.image_id is None or row.image_id == images[0].image_id for row in findings)


def test_unreadable_source_is_not_claimed_byte_verified(tmp_path):
    root, config = fixture_dataset(tmp_path)
    (root / "d/unsafe").symlink_to(tmp_path / "absent")
    output = tmp_path / "output"
    metadata = run_inventory(root, config, output, progress=False)
    assert not metadata["source_bytes_preserved"]
    assert metadata["source_entries_unverified"] == 1


def test_split_first_layouts(tmp_path):
    spec = DatasetSpec("d", "d", "train/images", "train/labels", {"0": "vehicle"})
    layouts = [(f"{split}/images", f"{split}/labels") for split in ["train", "valid", "test"]]

    for images, labels in layouts:
        (tmp_path / "d" / images).mkdir(parents=True)
        (tmp_path / "d" / labels).mkdir(parents=True)
        (tmp_path / "d" / images / "same.png").write_bytes(b"image")
        (tmp_path / "d" / labels / "same.txt").write_text("0 .5 .5 .1 .1")

    manifest = build_manifest(spec, freeze_sources(tmp_path, spec), layouts=layouts)
    assert len(manifest.images) == 3
    assert {row.original_split for row in manifest.images} == {"train", "val", "test"}
    assert all(row.association_state == "associated" for row in manifest.images)
    assert not manifest.issues


def test_mio_inclusive_coordinates_orphans_missing_and_invalid(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/gt_train.csv").write_text(
        "a,motorcycle,1,2,3,4\na,car,bad,2,3,4\nabsent,car,0,0,1,1\n"
    )
    spec = DatasetSpec(
        "d", "d", "train", ".", {"motorcycle": "motorcycle", "car": "car"}, "mio_tcd_csv"
    )
    a = image_record("a", annotation_refs=("d/gt_train.csv",), association_state="associated")
    b = image_record("b")
    result = read_annotations(tmp_path, spec, [a, b], report_orphans=True)
    assert len(result.annotations) == 1
    assert result.annotations[0].bbox_xyxy == (1.0, 2.0, 4.0, 5.0)
    assert result.annotations[0].raw_class_id is None
    assert result.annotations[0].annotation_id == stable_id("d", "d/gt_train.csv", 1)
    assert {row.code for row in result.issues} == {"invalid_csv_record", "orphan_annotation"}
    assert any(row.image_id == "b" and row.label_state == "missing" for row in result.observations)

    with pytest.raises(ValueError, match="identity"):
        read_annotations(tmp_path, spec, [a, a])


@pytest.mark.parametrize("radius", [0, 1, 4, 10, 63, 64])
def test_phash_index_matches_exhaustive_hamming(radius):
    rng = random.Random(17)
    values = [rng.getrandbits(64) for _ in range(75)] + [0, 1, 3, 7, (1 << 64) - 1]
    images = [
        image_record(f"{i:03}", perceptual_hash=f"{bits:016x}") for i, bits in enumerate(values)
    ]
    candidates, _ = find_candidates(Path("unused"), images, radius, include_phash=True)
    found = {
        (row.left_image_id, row.right_image_id, row.distance)
        for row in candidates
        if row.method == "phash"
    }
    expected = {
        (f"{a:03}", f"{b:03}", (values[a] ^ values[b]).bit_count())
        for a, b in itertools.combinations(range(len(values)), 2)
        if (values[a] ^ values[b]).bit_count() <= radius
    }
    assert found == expected


def test_phash_nontransitivity_and_unreadable_images(tmp_path):
    images = [
        image_record("a", perceptual_hash="0" * 16),
        image_record("b", perceptual_hash="0" * 15 + "1"),
        image_record("c", perceptual_hash="0" * 15 + "3"),
    ]
    candidates, _ = find_candidates(tmp_path, images, 1, include_phash=True)
    assert {
        (row.left_image_id, row.right_image_id) for row in candidates if row.method == "phash"
    } == {("a", "b"), ("b", "c")}
    hashed, _ = compute_perceptual_hashes(tmp_path, [replace(images[0], decode_state="unreadable")])
    assert hashed[0].perceptual_hash is None

    with pytest.raises(ValueError, match="limit"):
        find_candidates(tmp_path, images, 64, include_phash=True, max_candidates=1)


@pytest.mark.parametrize(
    "record_type",
    [
        SourceFile,
        ImageRecord,
        Annotation,
        AnnotationObservation,
        Issue,
        FormattingChange,
        DuplicateCandidate,
        DuplicateDecision,
        ImageDecision,
        ReviewItem,
    ],
)
def test_every_empty_schema_round_trips(tmp_path, record_type):
    path = tmp_path / f"{record_type.__name__}.parquet"
    write_records(path, [], record_type)
    assert list(read_records(path, record_type)) == []


def test_duplicate_records_preserve_types_and_no_overwrite(tmp_path):
    records = [DuplicateDecision("d", ("a", "b"), "unresolved", None, True, "reason", "evidence")]
    path = tmp_path / "decisions.parquet"
    write_records(path, records, DuplicateDecision)
    assert list(read_records(path, DuplicateDecision)) == records
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(FileExistsError):
        write_records(path, [], DuplicateDecision)

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_geometry_never_repairs_or_drops():
    image = image_record("a")
    rows = [
        Annotation("a", "a", "ref", "0", None, (-1.0, 0.0, 5.0, 5.0)),
        Annotation("b", "a", "ref", "0", None, (float("nan"), 0.0, 5.0, 5.0)),
    ]
    assert len(validate_annotations([image], rows)) == 2
    assert len(rows) == 2 and rows[0].bbox_xyxy[0] == -1


def test_output_inside_sources_and_unknown_resume_rejected(tmp_path):
    root, config = fixture_dataset(tmp_path)

    with pytest.raises(ValueError, match="outside"):
        run_inventory(root, config, root / "output", progress=False)

    with pytest.raises(ValueError, match="Resume"):
        run_inventory(root, config, tmp_path / "unknown", resume=True, progress=False)


def test_resolution_never_approves_labels():
    pair = DuplicateCandidate("a", "b", "sha256", None, "run")
    decisions, images, reviews = resolve_candidates([pair], [], [])
    assert decisions[0].relationship == "unresolved"
    assert decisions[0].representative_id is None
    assert {row.action for row in images} == {"hold"}
    assert len(reviews) == 1


def test_bad_class_id_types_rejected(tmp_path):
    _, config = fixture_dataset(tmp_path)
    data = yaml.safe_load(config.read_text())
    data["datasets"][0]["classes"] = {0: "vehicle"}
    config.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="strings"):
        load_datasets(config)


def test_json_failure_never_publishes(tmp_path):
    destination = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        write_json(destination, {"invalid": float("nan")})

    assert not destination.exists()


def test_lock_excludes_concurrent_writers_and_releases_on_exit(tmp_path):
    from preprocessing.runner import _run_lock

    with _run_lock(tmp_path), pytest.raises(ValueError, match="locked"), _run_lock(tmp_path):
        pytest.fail("Second writer must never enter")

    with _run_lock(tmp_path):
        assert (tmp_path / ".inventory.lock").is_file()


def test_mio_does_not_hide_reversed_source_geometry(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/gt.csv").write_text("a,car,10,0,9.5,2\n")
    spec = DatasetSpec("d", "d", "train", ".", {"car": "car"}, "mio_tcd_csv")
    image = image_record("a", annotation_refs=("d/gt.csv",))
    result = read_annotations(tmp_path, spec, [image])
    assert len(result.annotations) == 1
    assert result.annotations[0].bbox_xyxy == (10.0, 0.0, 10.5, 3.0)
    assert any(row.code == "invalid_geometry" for row in result.issues)


def test_empty_error_report_keeps_full_schema(tmp_path):
    import csv

    root, config = fixture_dataset(tmp_path)

    for path in (root / "d/labels").glob("*.txt"):
        path.write_text("0 .5 .5 .4 .4\n")

    output = tmp_path / "output"
    run_inventory(root, config, output, progress=False)

    with (output / "reports/validation_errors.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "dataset",
            "image_path",
            "source_ref",
            "issue_id",
            "stage",
            "severity",
            "error_type",
            "error_description",
        ]
        assert list(reader) == []


@pytest.mark.parametrize("duplicate_stem", [False, True])
def test_mio_ambiguity_never_becomes_missing_or_accepted(tmp_path, duplicate_stem):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/gt.csv").write_text("a,car,1,1,3,3\n")
    spec = DatasetSpec("d", "d", "train", ".", {"car": "car"}, "mio_tcd_csv")
    a = image_record("a", annotation_refs=("d/gt.csv",), association_state="ambiguous")
    images = [a]

    if duplicate_stem:
        images = [
            replace(a, association_state="associated"),
            replace(
                a, image_id="other", image_path="d/other/a.png", association_state="associated"
            ),
        ]

    result = read_annotations(tmp_path, spec, images)
    assert not result.annotations
    assert all(
        row.parse_state == "not_parsed" and row.label_state == "unknown"
        for row in result.observations
    )
    assert {row.code for row in result.issues} == {"ambiguous_association"}
