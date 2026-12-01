from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import yaml

from .contracts import Annotation, ClassRule, DatasetSpec, Issue, MappingAction, issue


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}

        for key, value in self.construct_pairs(node, deep=deep):
            if key in result:
                raise ValueError(f"Duplicate mapping key {key!r} at {node.start_mark}")

            result[key] = value

        return result


def _read_yaml(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return yaml.load(stream, Loader=_UniqueLoader)
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid taxonomy/rules file {path}: {exc}") from exc


def load_taxonomy(path: Path) -> dict[int, str]:
    data = _read_yaml(path)
    
    if (
        not isinstance(data, Mapping)
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("Taxonomy file must be a version 1 YAML mapping")

    classes = data.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError("Taxonomy must define a non-empty 'classes' mapping")

    taxonomy: dict[int, str] = {}
    for class_id, class_name in classes.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(f"Taxonomy class ID must be an integer: {class_id!r}")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError(f"Invalid taxonomy class name for ID {class_id!r}")
        taxonomy[class_id] = class_name

    if sorted(taxonomy) != list(range(len(taxonomy))):
        raise ValueError("Taxonomy IDs must be contiguous and start at 0")
    if len(set(taxonomy.values())) != len(taxonomy):
        raise ValueError("Taxonomy class names must be unique")

    return taxonomy

def load_rules(
    path: Path, datasets: list[DatasetSpec], taxonomy: dict[int, str]
) -> list[ClassRule]:
    # Load class rules and check that the original and final classes exist.
    data = _read_yaml(path)

    if (
        not isinstance(data, Mapping)
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("Class mapping file must be a version 1 YAML mapping")

    configured_datasets = data.get("datasets")
    if not isinstance(configured_datasets, Mapping):
        raise ValueError("Class mapping file must define a 'datasets' mapping")

    if any(type(dataset_id) is not str for dataset_id in configured_datasets):
        raise ValueError("Mapping dataset IDs must be strings")

    datasets_by_id = {dataset.dataset_id: dataset for dataset in datasets}
    if len(datasets_by_id) != len(datasets):
        raise ValueError("Dataset IDs must be unique")

    unknown_datasets = set(configured_datasets) - set(datasets_by_id)

    if unknown_datasets:
        raise ValueError(
            f"Mapping references unknown datasets: {sorted(unknown_datasets)}"
        )

    missing_datasets = set(datasets_by_id) - set(configured_datasets)

    if missing_datasets:
        raise ValueError(f"Datasets without mapping rules: {sorted(missing_datasets)}")

    taxonomy_names = set(taxonomy.values())
    rules: list[ClassRule] = []

    for dataset_id, dataset_data in configured_datasets.items():
        if not isinstance(dataset_data, Mapping):
            raise ValueError(f"Dataset {dataset_id!r} must define a mapping")

        classes = dataset_data.get("classes")
        if not isinstance(classes, Mapping):
            raise ValueError(f"Dataset {dataset_id!r} must define a 'classes' mapping")

        spec = datasets_by_id[dataset_id]
        seen_class_ids: set[str] = set()

        for class_id, rule_data in classes.items():
            raw_class_key = str(class_id)

            if raw_class_key not in spec.classes:
                raise ValueError(
                    f"Unknown class ID {raw_class_key!r} in dataset {dataset_id!r}"
                )
            if raw_class_key in seen_class_ids:
                raise ValueError(
                    f"Duplicate class ID {raw_class_key!r} in dataset {dataset_id!r}"
                )
            seen_class_ids.add(raw_class_key)

            if not isinstance(rule_data, Mapping):
                raise ValueError(
                    f"Class {raw_class_key!r} in {dataset_id!r} must define a mapping"
                )

            original_name = rule_data.get("original_name")
            if original_name != spec.classes[raw_class_key]:
                raise ValueError(
                    f"Class name mismatch for {dataset_id!r}, ID {raw_class_key!r}: "
                    f"expected {spec.classes[raw_class_key]!r}, got {original_name!r}"
                )

            action_value = rule_data.get("action")
            if not isinstance(action_value, str):
                raise ValueError(
                    f"Missing or invalid action for {dataset_id!r}, "
                    f"class {raw_class_key!r}"
                )

            try:
                action = MappingAction(action_value)
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported action {action_value!r} for {dataset_id!r}, "
                    f"class {raw_class_key!r}"
                ) from exc

            if action == MappingAction.UNMAPPED:
                raise ValueError(
                    f"Explicit action required for dataset {dataset_id!r}, class {raw_class_key!r}"
                )

            target_class = rule_data.get("target_class")
            if "reason" in rule_data:
                reason = rule_data["reason"]
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(
                        f"Invalid reason for {dataset_id!r}, class {raw_class_key!r}"
                    )
            else:
                reason = (
                    f"Configured {action.value} for source class {original_name!r}."
                )

            if target_class is not None and not isinstance(target_class, str):
                raise ValueError(
                    f"target_class must be a string or null for {dataset_id!r}, "
                    f"class {raw_class_key!r}"
                )
            if action == MappingAction.MAP and target_class not in taxonomy_names:
                raise ValueError(
                    f"Unknown target class {target_class!r} in dataset {dataset_id!r}"
                )
            if action != MappingAction.MAP and target_class is not None:
                raise ValueError(
                    f"Only 'map' rules may specify target_class "
                    f"({dataset_id!r}, class {raw_class_key!r})"
                )

            rules.append(
                ClassRule(
                    dataset_id=dataset_id,
                    raw_class_key=raw_class_key,
                    action=action,
                    target_class=target_class,
                    reason=reason,
                )
            )

        missing = set(spec.classes) - seen_class_ids
        if missing:
            raise ValueError(
                f"Dataset {dataset_id!r} has classes without rules: {sorted(missing)}"
            )

    return rules

    


def apply_mapping(
    spec: DatasetSpec,
    annotations: list[Annotation],
    rules: list[ClassRule],
    taxonomy: dict[int, str],
) -> tuple[list[Annotation], list[Issue]]:
    # Apply class rules without changing label IDs or box positions.
    rules_by_class: dict[str, ClassRule] = {}

    for rule in rules:
        if rule.dataset_id != spec.dataset_id:
            continue
        if rule.raw_class_key in rules_by_class:
            raise ValueError(
                f"Duplicate rule for class {rule.raw_class_key!r} "
                f"in dataset {spec.dataset_id!r}"
            )
        if rule.raw_class_key not in spec.classes:
            raise ValueError(
                f"Unknown class ID {rule.raw_class_key!r} "
                f"in dataset {spec.dataset_id!r}"
            )
        if rule.action == MappingAction.MAP and rule.target_class not in taxonomy.values():
            raise ValueError(f"Unknown target class {rule.target_class!r}")

        rules_by_class[rule.raw_class_key] = rule

    mapped: list[Annotation] = []
    findings: list[Issue] = []

    for annotation in annotations:
        class_key = annotation.raw_class_id

        if class_key is None and annotation.raw_class_name is not None:
            matches = [
                class_id
                for class_id, class_name in spec.classes.items()
                if class_name == annotation.raw_class_name
            ]
            if len(matches) == 1:
                class_key = matches[0]

        rule = rules_by_class.get(class_key) if class_key is not None else None

        if rule is None:
            mapped.append(
                replace(
                    annotation,
                    target_class=None,
                    mapping_action=MappingAction.UNMAPPED,
                )
            )
            findings.append(
                issue(
                    stage="mapping",
                    code="unmapped_class",
                    source_ref=annotation.source_ref,
                    message=(
                        f"No class mapping for {class_key!r} "
                        f"in dataset {spec.dataset_id!r}."
                    ),
                    image_id=annotation.image_id,
                    annotation_id=annotation.annotation_id,
                    source_text=(
                     class_key if class_key is not None else annotation.raw_class_name
                    ),
                )
            )
            continue

        mapped.append(
            replace(
                annotation,
                target_class=(
                    rule.target_class if rule.action == MappingAction.MAP else None
                ),
                mapping_action=rule.action,
            )
        )

        if rule.action == MappingAction.REQUIRES_RELABEL:
            findings.append(
                issue(
                    stage="mapping",
                    code="requires_relabel",
                    source_ref=annotation.source_ref,
                    message=f"Class needs review: {rule.reason}",
                    image_id=annotation.image_id,
                    annotation_id=annotation.annotation_id,
                    source_text=class_key or annotation.raw_class_name,
                    severity="warning",
                )
            )

    return mapped, findings
