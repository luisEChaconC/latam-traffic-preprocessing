from .contracts import CanonicalResult, DatasetSpec, Issue, SourceInventory, issue


    # Report unknown classes, unexpected formats and empty labels using the reader results.
def inspect_sources(
    spec: DatasetSpec, inventory: SourceInventory, canonical: CanonicalResult
) -> list[Issue]:
    # Se crea una lista vacia findings que contendrá objetos de tipo Issue 
    findings: list[Issue] = []
    know_class_ids = set(spec.classes)
    
    for annotation in canonical.annotations:
        if annotation.raw_class_id is not None:
            class_exists = annotation.raw_class_id in know_class_ids
        else:
            class_exists = annotation.raw_class_name in spec.classes.values()
        
        if not class_exists:
            class_description = (
                f"class_id = {annotation.raw_class_id!r}, "
                f"class_name = {annotation.raw_class_name!r}"
            )
            findings.append(
                issue(
                    stage="inspection",
                    code="unknown_class",
                    source_ref=annotation.source_ref,
                    message=(
                        f"Annotation references a class not declared in dataset "
                        f"{spec.dataset_id!r}: {class_description}."
                    ),
                    image_id=annotation.image_id,
                    annotation_id=annotation.annotation_id,
                    source_text=class_description,
                )
            )
    
    expected_format = spec.annotation_format.strip().casefold()
    
    for observation in canonical.observations:
        observed_format = observation.declared_format
        normalized_format = (
            observed_format.strip().casefold() if observed_format is not None else ""
        )
        
        if normalized_format != expected_format:
            display_format = observed_format if observed_format else "<missing>"
            findings.append (
                 issue(
                    stage="inspection",
                    code="unexpected_format",
                    source_ref=observation.source_ref,
                    message=(
                        f"Expected annotation format {spec.annotation_format!r}, "
                        f"found {display_format!r}."
                    ),
                    image_id=observation.image_id,
                    source_text=display_format,
                )
            )
            
        if  observation.label_state.strip().casefold() == "empty" or observation.record_count == 0:
            findings.append(
                issue(
                    stage="inspection",
                    code="empty_annotation",
                    source_ref=observation.source_ref,
                    message=(
                        "Annotation contains no objects; review it before treating "
                        "the image as a verified negative."
                    ),
                    image_id=observation.image_id,
                    source_text=observation.label_state,
                    severity="warning",
                )
            ) 
        
    return findings
