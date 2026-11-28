import random
from collections.abc import Iterable

from .contracts import ImageRecord, RandomSplitConfig, SplitAssignment


def assign_random_splits(
    images: Iterable[ImageRecord],
    config: RandomSplitConfig,
    *,
    keep_together: Iterable[Iterable[str]] = (),
) -> list[SplitAssignment]:
    # Inputs are the included selection; relationships join known duplicates only.
    ids = [image.image_id for image in images]

    if any(type(value) is not str or not value.strip() for value in ids):
        raise ValueError("Images require nonempty IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs in selection")

    parents = {value: value for value in ids}

    def root(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]

        return value

    for group in keep_together:
        if isinstance(group, str):
            raise ValueError("A duplicate group must be an iterable of image IDs")

        members = list(group)

        if any(type(value) is not str or value not in parents for value in members):
            raise ValueError("Duplicate groups must reference selected image IDs")

        for value in members[1:]:
            left, right = root(members[0]), root(value)
            parents[max(left, right)] = min(left, right)

    components = {}

    for value in sorted(ids):
        components.setdefault(root(value), []).append(value)

    groups = sorted(components.values())
    random.Random(config.seed).shuffle(groups)
    names = ("train", "val", "test")
    fractions = (config.train_fraction, config.val_fraction, config.test_fraction)
    targets = [len(ids) * fraction for fraction in fractions]
    counts = [0, 0, 0]
    assignments = []

    for group in groups:
        # Largest remaining image deficit; indivisible groups make ratios approximate.
        selected = max(
            (index for index in range(3) if fractions[index] > 0),
            key=lambda index: (targets[index] - counts[index], -index),
        )
        counts[selected] += len(group)
        assignments.extend(SplitAssignment(value, names[selected]) for value in group)

    return sorted(assignments, key=lambda row: row.image_id)
