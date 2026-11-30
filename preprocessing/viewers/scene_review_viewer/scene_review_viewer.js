/* Local proposal editor. State lives only in this page; it is never persisted. */
(() => {
  const bundle = JSON.parse(document.getElementById("scene-review-data").textContent);
  const status = document.getElementById("status");
  const sceneList = document.getElementById("scene-list");
  const controls = document.getElementById("controls");
  const unassigned = document.getElementById("unassigned");
  const images = new Map(bundle.images.map((image) => [image.image_id, image]));
  const groups = new Map(Object.entries(bundle.groups).map(([id, members]) => [id, [...members]]));
  let groupOrder = [...groups.keys()];
  const knownMemberships = new Map([...groups.entries()].map(([id, members]) => [id, [...members]]));
  const lineageReasons = new Map([...groups.keys()].map((id) => [id,
    [...new Set((bundle.scene_flags[id] || []).map((item) => item.reason))].sort()
  ]));
  const unassignedIds = new Set(bundle.readable_unassigned_ids);
  const displayed = new Set();
  const visiblePreviews = new Set();
  const decodedPreviews = new Set();
  const accepted = new Set();
  const previouslyReviewed = new Set([...groups].filter(([, members]) =>
    members.every((id) => images.get(id).review_state === "reviewed")
  ).map(([id]) => id));
  const operations = [];
  const undoStack = [];
  const selectedScenes = new Set();
  const selectedImages = new Set();
  const sessionId = `scene-review-${crypto.getRandomValues(new Uint8Array(16)).reduce((s, b) => s + b.toString(16).padStart(2, "0"), "")}`;
  let operationIdCounter = 0;
  let actionRunning = false;
  let rejectedWhileBusy = false;

  const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
  const button = (id, label) => `<button id="${id}">${esc(label)}</button>`;
  const selectedMemberIds = () => [...selectedImages].filter((id) => {
    for (const members of groups.values()) if (members.includes(id)) return true;
    return unassignedIds.has(id);
  }).sort();
  const codepointCompare = (left, right) => {
    const a = Array.from(left, (char) => char.codePointAt(0));
    const b = Array.from(right, (char) => char.codePointAt(0));
    for (let index = 0; index < Math.min(a.length, b.length); index += 1) {
      if (a[index] !== b[index]) return a[index] - b[index];
    }
    return a.length - b.length;
  };
  const membershipId = async (memberIds) => {
    const members = [...memberIds].sort(codepointCompare);
    const bytes = new TextEncoder().encode(JSON.stringify(["scene-v1", ...members]));
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return `scene-v1-${[...digest].map((byte) => byte.toString(16).padStart(2, "0")).join("")}`;
  };
  const currentReasons = (sceneIds) => [...new Set(sceneIds.flatMap((id) => lineageReasons.get(id) || []))].sort();
  const checkedReason = () => document.getElementById("reason").value.trim();
  const requireReason = () => {
    const reason = checkedReason();
    if (!reason) throw new Error("Añade cómo se consideró la evidencia o la incertidumbre previa.");
    return reason;
  };
  const updateStatus = (message) => { status.textContent = message; };
  const refuseDuringAction = () => {
    if (!actionRunning) return false;
    rejectedWhileBusy = true;
    updateStatus("Espera a que termine la operación actual antes de iniciar otra acción.");
    return true;
  };
  const captureEntries = (map, ids) => new Map([...new Set(ids)].map((id) => [id, {
    exists: map.has(id),
    value: map.get(id),
  }]));
  const captureSession = ({ groupIds, membershipIds = [], lineageIds = membershipIds,
    groupStateIds = groupIds, sceneSelectionIds = groupIds, orderIds = groupIds,
    imageIds = [], unassignedImageIds = [],
    clearSelectedImages = false }) => ({
    groups: captureEntries(groups, groupStateIds),
    knownMemberships: captureEntries(knownMemberships, membershipIds.filter((id) => !knownMemberships.has(id))),
    lineageReasons: captureEntries(lineageReasons, lineageIds),
    unassignedImageIds: [...unassignedImageIds],
    accepted: new Map([...new Set(groupIds)].map((id) => [id, accepted.has(id)])),
    previouslyReviewed: new Map([...new Set(groupIds)].map((id) => [id, previouslyReviewed.has(id)])),
    groupOrder: new Map([...new Set(orderIds)].map((id) => [id, groupOrder.indexOf(id)])),
    sceneSelectionIds: [...new Set(sceneSelectionIds)],
    selectedSceneIds: [...new Set(sceneSelectionIds)].filter((id) => selectedScenes.has(id)),
    imageSelectionIds: clearSelectedImages ? [...new Set(imageIds)] : [],
    selectedImageIds: clearSelectedImages ? [...new Set(imageIds)].filter((id) => selectedImages.has(id)) : [],
    operationCount: operations.length,
    undoCount: undoStack.length,
    reasonValue: controls.querySelector("#reason").value,
    targetId: controls.querySelector("#target").value,
  });
  const restoreEntries = (target, entries) => entries.forEach(({ exists, value }, key) => {
    if (exists) target.set(key, value);
    else target.delete(key);
  });
  const restoreFlags = (target, entries) => entries.forEach((value, key) => {
    if (value) target.add(key);
    else target.delete(key);
  });
  const restoreSession = (state) => {
    restoreEntries(groups, state.groups);
    restoreEntries(knownMemberships, state.knownMemberships);
    restoreEntries(lineageReasons, state.lineageReasons);
    state.unassignedImageIds.forEach((id) => unassignedIds.add(id));
    restoreFlags(accepted, state.accepted);
    restoreFlags(previouslyReviewed, state.previouslyReviewed);
    const orderIds = new Set(state.groupOrder.keys());
    groupOrder = groupOrder.filter((id) => !orderIds.has(id));
    [...state.groupOrder].filter(([, index]) => index >= 0).sort((left, right) => left[1] - right[1])
      .forEach(([id, index]) => groupOrder.splice(Math.min(index, groupOrder.length), 0, id));
    state.sceneSelectionIds.forEach((id) => selectedScenes.delete(id));
    state.selectedSceneIds.forEach((id) => selectedScenes.add(id));
    state.imageSelectionIds.forEach((id) => selectedImages.delete(id));
    state.selectedImageIds.forEach((id) => selectedImages.add(id));
    operations.splice(state.operationCount);
    undoStack.splice(state.undoCount);
  };
  const replaceGroupOrder = (previousIds, resultingIds) => {
    const affected = new Set([...previousIds, ...resultingIds]);
    const previousIndexes = previousIds.map((id) => groupOrder.indexOf(id)).filter((index) => index >= 0);
    let insertAt = groupOrder.length;
    if (previousIndexes.length) {
      insertAt = 0;
      for (let index = 0; index < Math.min(...previousIndexes); index += 1)
        if (!affected.has(groupOrder[index])) insertAt += 1;
    }
    groupOrder = groupOrder.filter((id) => !affected.has(id));
    groupOrder.splice(insertAt, 0, ...resultingIds);
  };
  const record = ({ action, inputSceneIds, inputImageIds, resultingGroups, resultingSceneIds, consumedSceneIds,
    reason, reviewedImageIds, undoState, acceptance = null, evidenceHandling = "" }) => {
    const completeGroups = resultingGroups.map((members, index) => ({
      scene_id: resultingSceneIds[index],
      image_ids: [...members].sort(codepointCompare),
    }));
    const carriedReasons = currentReasons(inputSceneIds);
    completeGroups.forEach((group) => lineageReasons.set(group.scene_id, carriedReasons));
    const sceneLineage = inputSceneIds.map((sceneId) => {
      const oldMembers = new Set(knownMemberships.get(sceneId) || []);
      return {
        from_scene_id: sceneId,
        to_scene_ids: completeGroups.filter((group) => group.image_ids.some((id) => oldMembers.has(id)))
          .map((group) => group.scene_id)
      };
    });
    completeGroups.forEach((group) => {
      if (!knownMemberships.has(group.scene_id)) knownMemberships.set(group.scene_id, [...group.image_ids]);
    });
    const sequence = operations.length + 1;
    operationIdCounter += 1;
    const affected = [...new Set([...inputImageIds, ...completeGroups.flatMap((group) => group.image_ids)])].sort();
    undoStack.push(undoState);
    operations.push({
      sequence,
      operation_id: `${sessionId}:op-${String(operationIdCounter).padStart(4, "0")}`,
      action,
      input_scene_ids: [...inputSceneIds],
      input_image_ids: [...inputImageIds].sort(),
      consumed_scene_ids: [...consumedSceneIds],
      scene_lineage: sceneLineage,
      affected_image_ids: affected,
      grouping_reasons: currentReasons(inputSceneIds),
      evidence_handling: evidenceHandling,
      reason,
      resulting_groups: completeGroups,
      accepted_scene_ids: acceptance ? [completeGroups[0].scene_id] : [],
      review_coverage: {
        displayed_image_ids: [...reviewedImageIds].sort(),
        scope: reviewedImageIds.length > 0 && affected.every((id) => reviewedImageIds.includes(id)) ? "exhaustive" : "sampled"
      },
      acceptance: acceptance ? { basis: acceptance, scene_id: completeGroups[0].scene_id } : null
    });
    render();
  };
  const imageCard = (id) => {
    const image = images.get(id);
    const evidence = image.evidence || {};
    const check = `<label class="pick"><input type="checkbox" data-image="${esc(id)}" ${selectedImages.has(id) ? "checked" : ""}> seleccionar</label>`;
    const source = image.preview
      ? `<img class="preview" loading="lazy" data-displayed="${esc(id)}" src="${esc(image.preview)}" alt="Vista previa ${esc(id)}">`
      : `<div class="missing">Vista previa no disponible<br>${esc(image.preview_error || image.decode_state || "no legible")}</div>`;
    const reasonLabels = {
      noise: "HDBSCAN no asignó esta imagen a un grupo",
      unreadable: "Imagen no legible durante la extracción",
      changed_content: "El contenido cambió desde la extracción"
    };
    const notes = [];
    if (evidence.reason) notes.push(reasonLabels[evidence.reason] || `Motivo: ${evidence.reason}`);
    if (typeof evidence.membership_strength === "number")
      notes.push(`Fuerza de pertenencia: ${evidence.membership_strength.toFixed(3)}`);
    if (evidence.contradiction)
      notes.push("Conflicto: el contenido exacto aparece en grupos distintos");
    if (Array.isArray(evidence.duplicate_evidence) && evidence.duplicate_evidence.length)
      notes.push(`Evidencia de duplicados: ${evidence.duplicate_evidence.length} referencia(s)`);
    const alternatives = Array.isArray(evidence.alternative_groups) ? evidence.alternative_groups : [];
    const alternativeHtml = alternatives.length
      ? `<p>Grupos alternativos cercanos: ${alternatives.map((item) => {
          const target = String(item.scene_id || "");
          const label = `${target}${typeof item.distance === "number" ? ` (${item.distance.toFixed(3)})` : ""}`;
          return groups.has(target)
            ? `<a href="#scene-${encodeURIComponent(target)}">${esc(label)}</a>`
            : esc(label);
        }).join(" · ")}</p>`
      : "";
    const evidenceHtml = notes.length || alternativeHtml
      ? `<div class="image-evidence">${notes.map((note) => `<p>${esc(note)}</p>`).join("")}${alternativeHtml}</div>`
      : "";
    return `<article class="image-card">${source}<div class="image-info"><strong>${esc(id)}</strong><br>${esc(image.dataset_id)} · ${esc(image.image_path)}<br>${image.width || "?"} × ${image.height || "?"}</div>${evidenceHtml}${check}</article>`;
  };
  const markPreviewDisplayed = (id) => {
    if (visiblePreviews.has(id) && decodedPreviews.has(id)) displayed.add(id);
  };
  const render = () => {
    const reasonValue = controls.querySelector("#reason")?.value || "";
    const targetId = controls.querySelector("#target")?.value || "";
    document.querySelectorAll("img[data-displayed]").forEach((image) => observer.unobserve(image));
    visiblePreviews.clear();
    sceneList.innerHTML = `<h2>Grupos propuestos (${groups.size})</h2>${groupOrder.map((id) => [id, groups.get(id)]).filter(([, members]) => members).map(([id, members]) => {
      const reasons = lineageReasons.get(id) || [];
      const neighbors = (bundle.candidate_neighbors[id] || []).filter((neighbor) => groups.has(neighbor));
      const alreadyAccepted = accepted.has(id) || previouslyReviewed.has(id);
      return `<section class="scene" id="scene-${esc(id)}" data-scene="${esc(id)}"><div class="scene-head">
        <label><input type="checkbox" data-scene-select="${esc(id)}" ${selectedScenes.has(id) ? "checked" : ""}> incluir grupo</label>
        <h3>${esc(id)} <span>${members.length} imágenes</span></h3>
        <p>${reasons.length ? `Evidencia previa que debe reconsiderarse: ${esc(reasons.join(", "))}` : "Sin flags automáticos"}</p>
        ${neighbors.length ? `<p>Comparar con: ${neighbors.map((neighbor) => `<a href="#scene-${encodeURIComponent(neighbor)}">${esc(neighbor)}</a>`).join(" · ")}</p>` : ""}
        <p>Identidad derivada de la membresía completa. Se muestran todos los miembros.</p>
        <button data-select-members="${esc(id)}">Seleccionar todos los miembros</button>
        <button data-clear-members="${esc(id)}">Quitar selección de este grupo</button>
        <button data-accept="${esc(id)}" ${alreadyAccepted ? "disabled" : ""}>${alreadyAccepted ? "Membresía ya aceptada" : "Aceptar esta membresía"}</button>
        <span>${accepted.has(id) ? "Aceptada en esta sesión" : previouslyReviewed.has(id) ? "Revisada en la revisión base" : "Pendiente de aceptación"}</span></div>
        <div class="image-grid">${members.map(imageCard).join("")}</div></section>`;
    }).join("")}`;
    unassigned.innerHTML = `<h2>Sin grupo (${unassignedIds.size} legibles)</h2><p>Solo se incluyen aquí imágenes legibles aptas para crear un grupo. Cada imagen puede formar un singleton.</p>
      <button id="select-unassigned">Seleccionar todas</button> <button id="clear-unassigned">Quitar selección</button>
      <div class="image-grid">${[...unassignedIds].sort().map(imageCard).join("")}</div>`;
    controls.innerHTML = `<div class="toolbar"><strong>Operaciones: ${operations.length}</strong>
      <label>Motivo / tratamiento de evidencia previa <input id="reason" maxlength="1000" placeholder="Describe brevemente la decisión" ${actionRunning ? "disabled" : ""}></label>
      <button id="undo" ${undoStack.length ? "" : "disabled"}>Deshacer última propuesta</button>
      ${button("merge", "Unir grupos seleccionados")}
      ${button("split", "Separar selección de un grupo")}
      <label>Destino para reasignar <select id="target" ${actionRunning ? "disabled" : ""}><option value="">Elige un grupo</option>${groupOrder.filter((id) => groups.has(id)).map((id) => `<option value="${esc(id)}">${esc(id)}</option>`).join("")}</select></label>
      ${button("reassign", "Reasignar imágenes seleccionadas")}
      ${button("create", "Crear grupo con imágenes sin asignar")}</div>
      <details><summary>Propuestas de esta sesión (${operations.length})</summary><ol>${operations.map((op) => `<li>${esc(op.action)} · ${esc(op.operation_id)} · ${op.affected_image_ids.length} imágenes</li>`).join("")}</ol></details>`;
    controls.querySelector("#reason").value = reasonValue;
    controls.querySelector("#target").value = groups.has(targetId) ? targetId : "";
    controls.querySelector("#undo").onclick = () => run(async () => {
      const previous = undoStack.pop();
      if (!previous) return;
      restoreSession(previous);
      render();
      controls.querySelector("#reason").value = previous.reasonValue;
      controls.querySelector("#target").value = groups.has(previous.targetId) ? previous.targetId : "";
      updateStatus("Se deshizo la última propuesta de esta sesión.");
    });
    sceneList.querySelectorAll("[data-scene-select]").forEach((input) => input.addEventListener("change", () => {
      if (refuseDuringAction()) {
        input.checked = selectedScenes.has(input.dataset.sceneSelect);
        return;
      }

      if (input.checked) selectedScenes.add(input.dataset.sceneSelect);
      else selectedScenes.delete(input.dataset.sceneSelect);
    }));
    sceneList.querySelectorAll("[data-select-members]").forEach((buttonEl) => buttonEl.onclick = () => {
      if (refuseDuringAction()) return;
      groups.get(buttonEl.dataset.selectMembers).forEach((id) => selectedImages.add(id)); render();
    });
    sceneList.querySelectorAll("[data-clear-members]").forEach((buttonEl) => buttonEl.onclick = () => {
      if (refuseDuringAction()) return;
      groups.get(buttonEl.dataset.clearMembers).forEach((id) => selectedImages.delete(id)); render();
    });
    unassigned.querySelector("#select-unassigned").onclick = () => {
      if (refuseDuringAction()) return;
      unassignedIds.forEach((id) => selectedImages.add(id)); render();
    };
    unassigned.querySelector("#clear-unassigned").onclick = () => {
      if (refuseDuringAction()) return;
      unassignedIds.forEach((id) => selectedImages.delete(id)); render();
    };
    controls.querySelector("#merge").onclick = () => run(async () => {
      const sources = [...document.querySelectorAll("[data-scene-select]:checked")].map((el) => el.dataset.sceneSelect);
      if (sources.length < 2) throw new Error("Selecciona al menos dos grupos completos para unir.");
      const memberIds = sources.flatMap((id) => groups.get(id));
      const viewed = memberIds.filter((id) => displayed.has(id));
      const merged = memberIds;
      const reason = requireReason();
      const newId = await membershipId(merged);
      const undoState = captureSession({ groupIds: [...sources, newId], membershipIds: [newId], lineageIds: [newId],
        imageIds: memberIds, clearSelectedImages: true });
      sources.forEach((id) => {
        accepted.delete(id);
        previouslyReviewed.delete(id);
        groups.delete(id);
        selectedScenes.delete(id);
      });
      selectedScenes.delete(newId);
      memberIds.forEach((id) => selectedImages.delete(id));
      groups.set(newId, merged);
      replaceGroupOrder(sources, [newId]);
      record({ action: "merge", inputSceneIds: sources, inputImageIds: memberIds,
        resultingGroups: [merged], resultingSceneIds: [newId], consumedSceneIds: sources, reason, reviewedImageIds: viewed,
        undoState,
        evidenceHandling: "La propuesta registra la evidencia anterior; el motivo describe cómo se consideró." });
      updateStatus("Unión propuesta; requiere aceptación explícita.");
    });
    controls.querySelector("#split").onclick = () => run(async () => {
      const members = selectedMemberIds();
      const sources = [...groups].filter(([, ids]) => members.some((id) => ids.includes(id)));
      if (sources.length !== 1) throw new Error("Selecciona imágenes de un solo grupo; todos sus miembros están visibles.");
      const [sceneId, sourceMembers] = sources[0];
      const moved = members.filter((id) => sourceMembers.includes(id));
      const remainder = sourceMembers.filter((id) => !moved.includes(id));
      if (!moved.length || !remainder.length) throw new Error("La separación necesita dos particiones no vacías.");
      const reason = requireReason();
      const viewed = sourceMembers.filter((id) => displayed.has(id));
      const results = [moved, remainder];
      const resultIds = await Promise.all(results.map((part) => membershipId(part)));
      const undoState = captureSession({ groupIds: [sceneId, ...resultIds], membershipIds: resultIds,
        imageIds: sourceMembers, clearSelectedImages: true });
      groups.delete(sceneId); accepted.delete(sceneId); previouslyReviewed.delete(sceneId);
      selectedScenes.delete(sceneId);
      resultIds.forEach((id) => selectedScenes.delete(id));
      results.forEach((part, index) => groups.set(resultIds[index], part));
      sourceMembers.forEach((id) => selectedImages.delete(id));
      replaceGroupOrder([sceneId], resultIds);
      record({ action: "split", inputSceneIds: [sceneId], inputImageIds: sourceMembers,
        resultingGroups: results, resultingSceneIds: resultIds, consumedSceneIds: [sceneId], reason, reviewedImageIds: viewed,
        undoState,
        evidenceHandling: "Reconsidera explícitamente los motivos anteriores al proponer esta partición." });
      updateStatus("Partición completa propuesta; ambos grupos requieren aceptación.");
    });
    controls.querySelector("#reassign").onclick = () => run(async () => {
      const members = selectedMemberIds();
      const sources = [...groups].filter(([, ids]) => members.some((id) => ids.includes(id)));
      const targetId = controls.querySelector("#target").value;
      if (sources.length !== 1 || !groups.has(targetId) || sources[0][0] === targetId)
        throw new Error("Selecciona imágenes de un único grupo y un destino distinto.");
      const [sourceId, sourceMembers] = sources[0];
      const moved = members.filter((id) => sourceMembers.includes(id));
      const sourceRemainder = sourceMembers.filter((id) => !moved.includes(id));
      if (!moved.length) throw new Error("Selecciona al menos una imagen del grupo de origen.");
      const targetMembers = groups.get(targetId);
      const reason = requireReason();
      const affected = [...sourceMembers, ...targetMembers];
      const viewed = affected.filter((id) => displayed.has(id));
      const results = [targetMembers.concat(moved)];
      if (sourceRemainder.length) results.push(sourceRemainder);
      const resultIds = await Promise.all(results.map((part) => membershipId(part)));
      const undoState = captureSession({ groupIds: [sourceId, targetId, ...resultIds], membershipIds: resultIds,
        imageIds: affected, clearSelectedImages: true });
      groups.delete(sourceId); groups.delete(targetId); accepted.delete(sourceId); accepted.delete(targetId);
      previouslyReviewed.delete(sourceId); previouslyReviewed.delete(targetId);
      selectedScenes.delete(sourceId); selectedScenes.delete(targetId);
      resultIds.forEach((id) => selectedScenes.delete(id));
      results.forEach((part, index) => groups.set(resultIds[index], part));
      affected.forEach((id) => selectedImages.delete(id));
      replaceGroupOrder([sourceId, targetId], resultIds);
      record({ action: "reassign", inputSceneIds: [sourceId, targetId], inputImageIds: affected,
        resultingGroups: results, resultingSceneIds: resultIds, consumedSceneIds: [sourceId, targetId], reason, reviewedImageIds: viewed,
        undoState,
        evidenceHandling: "Se conserva la evidencia de origen y destino; el motivo explica el cambio." });
      updateStatus("Reasignación completa propuesta; los grupos resultantes requieren aceptación.");
    });
    controls.querySelector("#create").onclick = () => run(async () => {
      const members = selectedMemberIds().filter((id) => unassignedIds.has(id));
      if (!members.length) throw new Error("Selecciona imágenes legibles sin grupo; también se admite una sola.");
      const reason = requireReason();
      const viewed = members.filter((id) => displayed.has(id));
      const id = await membershipId(members);
      const undoState = captureSession({ groupIds: [id], membershipIds: [id],
        imageIds: members, unassignedImageIds: members, clearSelectedImages: true });
      members.forEach((memberId) => unassignedIds.delete(memberId));
      groups.set(id, members);
      selectedScenes.delete(id);
      members.forEach((memberId) => selectedImages.delete(memberId));
      replaceGroupOrder([], [id]);
      record({ action: "create_group", inputSceneIds: [], inputImageIds: members,
        resultingGroups: [members], resultingSceneIds: [id], consumedSceneIds: [], reason, reviewedImageIds: viewed,
        undoState,
        evidenceHandling: "Creado desde imágenes legibles antes no asignadas." });
      updateStatus("Grupo propuesto; requiere aceptación explícita.");
    });
    sceneList.querySelectorAll("[data-accept]").forEach((buttonEl) => buttonEl.onclick = () => run(async () => {
      const id = buttonEl.dataset.accept;
      if (accepted.has(id) || previouslyReviewed.has(id)) {
        updateStatus("Esta membresía ya fue aceptada; no se añadió otra propuesta.");
        return;
      }

      const members = groups.get(id);
      const viewed = members.filter((member) => displayed.has(member));
      if (!viewed.length) throw new Error("Abre al menos una vista previa del grupo antes de aceptarlo.");
      const exhaustive = members.every((member) => displayed.has(member));
      const undoState = captureSession({ groupIds: [id], groupStateIds: [], lineageIds: [id], sceneSelectionIds: [] });
      accepted.add(id);
      record({ action: "accept", inputSceneIds: [id], inputImageIds: members,
        resultingGroups: [members], resultingSceneIds: [id], consumedSceneIds: [], reason: "Aceptación explícita de la membresía propuesta.",
        reviewedImageIds: viewed, undoState, acceptance: exhaustive ? "exhaustive" : "sampled" });
      updateStatus(exhaustive ? "Aceptación exhaustiva registrada en esta sesión." : "Aceptación con revisión de muestra registrada; cobertura parcial.");
    }));
    document.querySelectorAll("[data-image]").forEach((input) => input.addEventListener("change", () => {
      if (refuseDuringAction()) {
        input.checked = selectedImages.has(input.dataset.image);
        return;
      }

      if (input.checked) selectedImages.add(input.dataset.image); else selectedImages.delete(input.dataset.image);
    }));
    document.querySelectorAll("img[data-displayed]").forEach((image) => {
      const id = image.dataset.displayed;
      image.addEventListener("load", async () => {
        if (!image.naturalWidth) return;
        try { await image.decode(); } catch { return; }
        decodedPreviews.add(id); markPreviewDisplayed(id);
      }, { once: true });
      if (image.complete && image.naturalWidth) {
        image.decode().then(() => { decodedPreviews.add(id); markPreviewDisplayed(id); }).catch(() => {});
      }
      observer.observe(image);
    });
  };
  const observer = new IntersectionObserver((entries) => entries.forEach((entry) => {
    const id = entry.target.dataset.displayed;
    if (entry.isIntersecting) { visiblePreviews.add(id); markPreviewDisplayed(id); }
    else visiblePreviews.delete(id);
  }), { threshold: 0.55 });
  const run = async (action) => {
    if (refuseDuringAction()) return;
    actionRunning = true;
    rejectedWhileBusy = false;
    const reasonField = controls.querySelector("#reason");
    const targetField = controls.querySelector("#target");
    if (reasonField) reasonField.disabled = true;
    if (targetField) targetField.disabled = true;
    try { await action(); }
    catch (error) { updateStatus(error.message || String(error)); }
    finally {
      actionRunning = false;
      const currentReasonField = controls.querySelector("#reason");
      const currentTargetField = controls.querySelector("#target");
      if (currentReasonField) currentReasonField.disabled = false;
      if (currentTargetField) currentTargetField.disabled = false;
      if (rejectedWhileBusy) {
        rejectedWhileBusy = false;
        updateStatus("La acción adicional no se aplicó; la operación anterior ya terminó.");
      }
    }
  };

  document.getElementById("download").onclick = async () => run(async () => {
    const decision = {
      schema: "scene-review-decisions", schema_version: 1,
      identity_rule: "scene-v1-membership-sha256",
      status: "unapplied_proposals",
      base_revision: bundle.base_revision,
      viewer_snapshot_id: bundle.snapshot_id,
      session_id: sessionId,
      operations: [...operations]
    };
    const blob = new Blob([JSON.stringify(decision, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url; anchor.download = `scene-review-${sessionId}.json`;
    document.body.append(anchor); anchor.click(); anchor.remove(); URL.revokeObjectURL(url);
    updateStatus("JSON de propuestas descargado por el navegador; sigue sin aplicar.");
  });

  try {
    if (!crypto.subtle || !crypto.getRandomValues) throw new Error("Este navegador no ofrece las funciones criptográficas necesarias.");
    render();
  } catch (error) { updateStatus(error.message || String(error)); }
})();
