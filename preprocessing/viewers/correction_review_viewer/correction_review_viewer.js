(() => {
  const data = JSON.parse(document.getElementById("bundle").textContent);
  const pageSize = 20;
  const storageKey = `correction-review:v1:${data.session_id}:${data.snapshot_id}`;
  const pilotControlSection = document.getElementById("pilot-controls");
  const pilotControlCases = document.getElementById("pilot-control-cases");
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);

  const actor = (window.prompt("Nombre o identificador del revisor") || "").trim();
  const decisions = new Map();
  const cases = document.getElementById("cases");
  let page = 0;
  let lastVisitedIndex = -1;
  let statusMessage = "";
  const knownReviews = new Set(data.cases.map((item) => item.review_id));
  const finalOutcomes = new Set(["accept", "reject"]);

  document.getElementById("actor").textContent = actor || "No indicado";

  const pilotControls = data.pilot_controls || [];
  pilotControlSection.hidden = pilotControls.length === 0;
  pilotControlCases.innerHTML = pilotControls.map((control) => {
    const image = data.images[control.image_id];
    const preview = image.preview
      ? `<div class="stage"><img src="${esc(image.preview)}" alt="Control del piloto"></div>`
      : `<p class="error">Vista no disponible: ${esc(image.preview_error)}</p>`;
    return `<article class="pilot-control">
      <h3>${esc(control.source_image_id || control.image_id)}</h3>
      <p>${esc(control.dataset)} · Resultado del piloto: ${esc(control.outcome)}</p>
      ${preview}
      ${control.note ? `<p>Nota: ${esc(control.note)}</p>` : ""}
      <p class="status">Solo informativo; no se cambiarán las etiquetas.</p>
    </article>`;
  }).join("");

  function saveLocally() {
    try {
      localStorage.setItem(storageKey, JSON.stringify([...decisions.values()]));
      statusMessage = "Avance guardado en este navegador.";
    } catch (error) {
      statusMessage =
        `No se pudo guardar el avance en este navegador: ${error.message}. ` +
        "Descarga un JSON antes de cerrar esta página.";
    }
  }

  function loadDocument(documentValue, replace = false) {
    if (
      !documentValue
      || documentValue.schema !== "correction-review-decisions"
      || documentValue.schema_version !== 1
      || documentValue.base_revision !== data.base_revision
      || documentValue.viewer_snapshot_id !== data.snapshot_id
      || documentValue.session_id !== data.session_id
      || !Array.isArray(documentValue.decisions)
    ) {
      throw new Error("El archivo pertenece a otra revisión o tiene un formato inválido.");
    }

    const incoming = new Map();
    for (const decision of documentValue.decisions) {
      if (
        !decision
        || !knownReviews.has(decision.review_id)
        || decision.base_artifact_ref !== data.base_revision
        || !["accept", "reject", "defer", "edit"].includes(decision.outcome)
        || typeof decision.actor !== "string"
        || !decision.actor.trim()
        || incoming.has(decision.review_id)
      ) {
        throw new Error("El JSON contiene decisiones inválidas o duplicadas.");
      }
      incoming.set(decision.review_id, decision);
    }

    if (replace) decisions.clear();
    for (const [reviewId, decision] of incoming) decisions.set(reviewId, decision);
    saveLocally();
    statusMessage = `Se cargaron ${incoming.size} decisiones. ${statusMessage}`;
    page = 0;
    render();
  }

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) {
      loadDocument({
        schema: "correction-review-decisions",
        schema_version: 1,
        base_revision: data.base_revision,
        viewer_snapshot_id: data.snapshot_id,
        session_id: data.session_id,
        decisions: JSON.parse(saved),
      });
      statusMessage = `Se reanudó el avance guardado (${decisions.size} decisiones).`;
    }
  } catch (error) {
    statusMessage = `No se pudo reanudar el avance guardado: ${error.message}`;
  }

  function drawBox(box, className, label) {
    const [x1, y1, x2, y2] = box;
    return `<rect class="${className}" x="${x1}" y="${y1}" ` +
      `width="${x2 - x1}" height="${y2 - y1}" fill="none" stroke-width="3"/>` +
      `<text x="${x1}" y="${Math.max(14, y1)}" fill="white" ` +
      `stroke="black" stroke-width="0.5">${esc(label)}</text>`;
  }

  function decisionDocument() {
    return {
      schema: "correction-review-decisions",
      schema_version: 1,
      base_revision: data.base_revision,
      viewer_snapshot_id: data.snapshot_id,
      session_id: data.session_id,
      decisions: [...decisions.values()],
    };
  }

  function render() {
    const showAll = document.getElementById("show-all").checked;
    const visibleCases = data.cases
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => showAll || !decisions.has(item.review_id));
    const pageCount = Math.max(1, Math.ceil(visibleCases.length / pageSize));
    page = Math.min(page, pageCount - 1);
    const pageCases = visibleCases.slice(page * pageSize, (page + 1) * pageSize);

    cases.innerHTML = pageCases.map(({ item, index }) => {
      const image = data.images[item.image_id];
      const overlay = item.parents.map((parent) =>
        drawBox(
          parent.bbox_xyxy,
          parent.target_class === "person" ? "person" : "vehicle",
          parent.target_class,
        )
      ).join("");

      const proposalBox = item.bbox_xyxy
        ? drawBox(item.bbox_xyxy, "proposal", "propuesta")
        : "";

      const imagePanel = image.preview
        ? `<div class="stage">
             <img src="${esc(image.preview)}" alt="Vista previa">
             <svg viewBox="0 0 ${image.width} ${image.height}" preserveAspectRatio="none">
               ${overlay}${proposalBox}
             </svg>
           </div>`
        : `<p class="error">Vista no disponible: ${esc(image.preview_error)}</p>`;

      const decision = decisions.get(item.review_id);
      const acceptDisabled = item.state !== "proposed" || !image.preview || !actor;
      const editDisabled = item.allow_cvat_edit === false || !image.preview || !actor;
      const decisionInputId = `reason-${item.review_id}`;

      return `<article data-index="${index}">
        <h2>${esc(item.target_class || "Caso sin resolver")} — ${esc(item.state)}</h2>
        <p>${esc(item.reason)}</p>
        ${imagePanel}
        <p>Evidence: <code>${esc(JSON.stringify(item.evidence))}</code></p>
        <label for="${esc(decisionInputId)}">Nota opcional:</label>
        <input id="${esc(decisionInputId)}" value="${esc(decision?.reason || "")}">
        <div>
          <button data-action="accept" data-review="${esc(item.review_id)}"
            ${acceptDisabled ? "disabled" : ""}>Aceptar</button>
          <button data-action="edit" data-review="${esc(item.review_id)}"
            ${editDisabled ? "disabled" : ""}>Marcar para edición CVAT</button>
          <button data-action="reject" data-review="${esc(item.review_id)}"
            ${!actor ? "disabled" : ""}>Rechazar</button>
          <button data-action="defer" data-review="${esc(item.review_id)}"
            ${!actor ? "disabled" : ""}>Dejar pendiente</button>
        </div>
        <p class="status">${decision ? `Registrada: ${esc(decision.outcome)}` : "Sin decisión"}</p>
      </article>`;
    }).join("");

    const finalized = [...decisions.values()].filter(
      (decision) => finalOutcomes.has(decision.outcome),
    ).length;
    document.getElementById("progress").textContent =
      `${finalized} / ${data.cases.length} casos finalizados; ` +
      `${decisions.size} con decisión registrada`;
    document.getElementById("page").textContent =
      `Página ${page + 1} de ${pageCount} (${visibleCases.length} casos por revisar)`;
    document.getElementById("previous-page").disabled = page === 0;
    document.getElementById("next-page").disabled = page >= pageCount - 1;
    document.getElementById("next-undecided").disabled = visibleCases.length === 0;
    document.getElementById("status").textContent = statusMessage;
  }

  cases.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    if (!actor) {
      alert("Se requiere el identificador del revisor.");
      return;
    }

    const reviewId = button.dataset.review;
    lastVisitedIndex = Number(button.closest("article").dataset.index);
    const reason = document.getElementById(`reason-${reviewId}`)?.value || "";
    decisions.set(reviewId, {
      decision_id: `correction-${data.session_id}-${reviewId}`,
      review_id: reviewId,
      base_artifact_ref: data.base_revision,
      outcome: button.dataset.action,
      actor,
      payload_ref: null,
      reason,
    });
    statusMessage = "";
    saveLocally();
    render();
  });

  document.getElementById("previous-page").addEventListener("click", () => {
    const currentPageCases = cases.querySelectorAll("article[data-index]");
    if (currentPageCases.length) {
      lastVisitedIndex = Number(currentPageCases[0].dataset.index) - 1;
    }
    page = Math.max(0, page - 1);
    render();
  });
  document.getElementById("next-page").addEventListener("click", () => {
    const currentPageCases = cases.querySelectorAll("article[data-index]");
    if (currentPageCases.length) {
      lastVisitedIndex = Number(currentPageCases[currentPageCases.length - 1].dataset.index);
    }
    page += 1;
    render();
  });
  document.getElementById("next-undecided").addEventListener("click", () => {
    const findFrom = (start) => data.cases.findIndex(
      (item, index) => index >= start && !decisions.has(item.review_id),
    );
    let index = findFrom(lastVisitedIndex + 1);
    if (index < 0) index = findFrom(0);
    if (index >= 0) {
      document.getElementById("show-all").checked = false;
      page = Math.floor(
        data.cases
          .slice(0, index)
          .filter((item) => !decisions.has(item.review_id))
          .length / pageSize,
      );
      lastVisitedIndex = index - 1;
    }
    render();
  });
  document.getElementById("show-all").addEventListener("change", () => {
    page = 0;
    lastVisitedIndex = -1;
    render();
  });
  document.getElementById("import-decisions").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      loadDocument(JSON.parse(await file.text()));
    } catch (error) {
      statusMessage = `No se pudo cargar el JSON: ${error.message}`;
      render();
    } finally {
      event.target.value = "";
    }
  });
  document.getElementById("download").addEventListener("click", () => {
    const blob = new Blob(
      [JSON.stringify(decisionDocument(), null, 2) + "\n"],
      { type: "application/json;charset=utf-8" },
    );
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `correction-decisions-${data.session_id}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 0);
    statusMessage = `Descargadas ${decisions.size} decisiones.`;
    render();
  });

  render();
})();
