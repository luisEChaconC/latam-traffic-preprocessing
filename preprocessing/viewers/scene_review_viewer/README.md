# Scene review viewer

PR 2 packages retained images and the completed PR 1 scene artifacts for local
human review. The viewer never changes the input artifacts or applies a decision.
Choices live only in the open browser page; download one JSON proposal file for
PR 3. Closing or reloading the page discards the session.

## Export

```sh
latam-preprocess scene-review-export \
  --root /data/images \
  --manifest /runs/manifest.parquet \
  --selection /runs/selection.parquet \
  --grouping /runs/scene-groups \
  --output /runs/scene-review-viewer
```

`--output` must be a new directory outside the source-image root and grouping
directory. Open its `index.html` in a browser. The exporter checks the completed
run, its artifact digests, the manifest and selection digests, and exact image
coverage. It creates JPEG thumbnails and verifies each source against the image
hash in the manifest before showing it. Missing or changed images have no
preview; changed images cannot be accidentally reviewed as if they were the
version used to generate the grouping.

## Decision exchange, schema version 1

`scene_review_decisions.schema.json` is the structural JSON Schema for the
download. Its root pins `base_revision` and `viewer_snapshot_id`, identifies a
review `session_id`, and marks the file as `unapplied_proposals`. `operations`
is ordered by one-based `sequence`; each operation has a unique `operation_id`,
action, exact input scene and image IDs, consumed scenes, full resulting
memberships and derived scene IDs, explicit old-to-new `scene_lineage`, review coverage, grouping reasons, and an
explicit reason/evidence-handling note. The `scene-v1-membership-sha256` rule
matches PR 1: hash the compact UTF-8 JSON array `["scene-v1", ...sorted_image_ids]`
with SHA-256 and prefix it with `scene-v1-`.

Actions are `accept`, `merge`, `split`, `reassign`, and `create_group`. An accept
operation records the exact membership plus whether review coverage was sampled
or exhaustive. Editing a membership invalidates acceptance for the consumed
groups; every resulting group remains pending until separately accepted. A split
records both complete disjoint partitions. A reassignment records the entire
source and destination before and after the move, including an empty source as a
consumed group. Creating groups permits a singleton and only uses readable,
previously unassigned images.

`review_coverage.displayed_image_ids` lists previews actually brought into view;
`scope` distinguishes sampled from exhaustive coverage. It does not claim that a
download was saved or that any decision was applied. The exporter includes the
viewer asset digests and a snapshot digest covering the pinned run inputs,
evidence, image/preview hashes, flags and group memberships.

The JSON Schema validates structure. PR 3 must also validate sequences,
operation references, full membership coverage, derived IDs, dependencies,
acceptance and the pinned snapshot against the supplied base revision before
applying the complete file.
