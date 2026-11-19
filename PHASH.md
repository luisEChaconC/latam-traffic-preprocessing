# Perceptual duplicate candidates

`find_candidates(root, images, max_phash_distance=None, *, max_candidates=2_000_000)`
always compares recorded SHA-256 values. Omitting the threshold, or passing `None`,
runs only SHA-256 and does not load the perceptual-hash dependencies. An integer
from 0 through 64 additionally compares pHashes with an inclusive Hamming-distance
threshold. Booleans, floating-point numbers, strings and out-of-range values raise
`ValueError`, including for an empty selection.

`include_phash` is removed. Replace `find_candidates(root, images, n,
include_phash=True)` with `find_candidates(root, images, n)`. SHA-only callers must
omit the threshold or explicitly pass `None`; an integer now always enables pHash.
The inventory branch's CLI supplies an integer threshold and therefore continues
to request perceptual comparison after its consumer is updated following merge.
That CLI is not part of this standalone PR's `main` base.

Compute compatible hashes with `compute_perceptual_hashes(root, images)`, which
returns replacement image records and findings without modifying sources.
It uses ImageHash 4.3.2, a 64-bit hash, highfreq_factor=4, first-frame Pillow loading,
no explicit EXIF transpose, white background for transparency and RGB conversion
before library grayscale/Lanczos/DCT. Unreadable images retain no fabricated hash.
Record `phash_profile()` and the threshold with any persisted run; an unversioned
precomputed string alone does not establish compatible provenance.

Comparison uses an exact multi-index Hamming search. At threshold 64 all pairs
qualify; output can be quadratic. The explicit candidate cap raises instead of
silently truncating. Candidates are ordered pairs of distinct image IDs, with
`method="phash"` and integer distance; SHA-256 retains its smallest-ID star policy
and `distance=None`. Perceptual distance zero does not prove equal file bytes.

This first feature preserves the existing method-specific overlap policy.
Suppression of perceptual pairs sharing a valid SHA-256 is a separate feature/PR.
Neither method approves labels, representatives, exclusions, scenes or cameras.
Historical datasets and inventory artifacts are not changed or recomputed.

Verification uses small synthetic images and exhaustive comparisons of known bit
hashes, including thresholds 0 and 64 and invalid threshold types. No corpus run
is necessary to verify this interface change.
