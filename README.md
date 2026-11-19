# LATAM traffic source inventory

The CLI integrates source freezing, image identities and label associations,
Pillow inspection, YOLO/MIO-TCD canonical reading, geometric/class checks,
SHA-256/pHash candidates, typed Parquet persistence and CSV/text reports.
Sources are read only. No final taxonomy, label completeness, duplicate
representatives, rider corrections or experimental splits are approved by inventory.

## Run

Python 3.11+ on a local POSIX filesystem is required. Install the package and its
declared dependencies in a virtual environment:

```bash
python -m pip install -e '.[dev]'
python -m preprocessing.cli --help
python -m preprocessing.cli \
  --root /path/to/test-datasets \
  --config config/inventory-test-datasets.yaml \
  --output /path/outside/sources/reports/pilot --limit 24
python -m preprocessing.cli \
  --root /path/to/test-datasets \
  --config config/inventory-test-datasets.yaml \
  --output /path/outside/sources/reports/full --phash-distance 2
```

The installed `latam-inventory` entry point accepts the same arguments. Config
declares source identity/layout, original classes and provenance; it never supplies
a target taxonomy. The supplied config covers the three provided local datasets.
MIO `gt_train.csv` contains ground truth; `your_result_*.csv` are random example
predictions and are never used as labels. Its inclusive integer CSV boxes become
continuous pixel edges by adding one to each upper endpoint, with source defects
retained. YOLO normalized coordinates use original image dimensions.

`--limit` selects a deterministic pilot per dataset, round-robin over original
partitions. Freezing still hashes every source file so selection retains source
provenance; pilot image-specific findings refer only to selected images. The
default pHash threshold is 4 of 64 bits, inclusive, an operational candidate
parameter rather than a curation decision. Change it with `--phash-distance`.
For the supplied full selection use 2: threshold 4 produces 2,503,459 pairs,
exceeding the default two-million safety cap; threshold 2 produces 763,520 pairs.
This changes the declared candidate definition, never silently truncates it.
ImageHash 4.3.2 and all effective dependency versions/preparation settings are
recorded in `request.json`. Search uses an exact disjoint-block Hamming index.
No similarity is treated as transitive or as scene membership. A safety limit
(`--max-candidates`) aborts rather than silently truncating perceptual output.

## Results and recovery

The output directory must be fresh and outside the runtime source tree. Tables
are in `result/`: `source_files`, `master_manifest`, `annotations_canonical`,
`observations`, `issues`, `formatting_changes`, duplicate candidates/decisions,
image decisions and review items, all as typed versioned Parquet. Empty tables
retain their schemas. `reports/` contains dataset/class/provenance summaries,
validation errors, exact review groups, perceptual pairs, a text inventory and
curation readiness. Paths and original partitions remain source metadata.

Each completed stage/chunk has a marker with file and typed row digests. Writes
never replace completed artifacts. Resume an interrupted invocation with identical
root/config/options and `--resume`:

```bash
python -m preprocessing.cli --root /path/to/test-datasets \
  --config config/inventory-test-datasets.yaml \
  --output /path/outside/sources/reports/full --phash-distance 2 --resume
```

Code, configuration, dependency or source path/stat changes reject reuse. Completed
chunks are read/validated, not decoded again; only the current incomplete owned
stage is retried. Source freezing and canonical parsing checkpoint per dataset;
image decoding/hashing checkpoints default to 256 images. Final byte rehashing
checks preservation independently of metadata. Unreadable/special sources remain
explicitly unverified. A persistent `flock` file prevents concurrent writers and
releases automatically on process death. Do not delete that lock file while a run
is active. An interrupted run lacks the final `run.json` completion marker.

This is coarse local recovery, not a general cache or atomic filesystem snapshot.
Keep source files stable. A complete run still contains findings requiring
curation; `curation_readiness.json` records prerequisites for later stages.

## Verify

```bash
python -m pytest tests -q --basetemp=/path/to/reports/test-workspaces \
  -o cache_dir=/path/to/reports/pytest-cache
ruff check preprocessing tests --cache-dir=/path/to/reports/ruff-cache
ruff format --check preprocessing tests --cache-dir=/path/to/reports/ruff-cache
```

Tests cover geometry, invalid/unconvertible records, associations, source
preservation, all ten empty schemas, NaN persistence, exact/near candidates,
Hamming-index completeness against exhaustive comparisons, review holds,
overwrite/corruption failures, interruption recovery and writer exclusion.
Synthetic datasets are generated under the chosen test-workspace directory.
