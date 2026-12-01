(() => {
  const data = JSON.parse(document.getElementById("bundle").textContent);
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

  document.getElementById("actor").textContent = actor || "No indicado";

  function drawBox(box, className, label) {
    const [x1, y1, x2, y2] = box;
    return `<rect class="${className}" x="${x1}" y="${y1}" ` +
      `width="${x2 - x1}" height="${y2 - y1}" fill="none" stroke-width="3"/>` +
      `<text x="${x1}" y="${Math.max(14, y1)}" fill="white" ` +
      `stroke="black" stroke-width="0.5">${esc(label)}</text>`;
  }

  function render() {
    cases.innerHTML = data.cases.map((item) => {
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

      return `<article>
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

    document.getElementById("progress").textContent =
      `${decisions.size} / ${data.cases.length} casos con decisión`;
  }

  cases.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    if (!actor) {
      alert("Se requiere el identificador del revisor.");
      return;
    }

    const reviewId = button.dataset.review;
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
    render();
  });

  document.getElementById("download").addEventListener("click", () => {
    const decisionDocument = {
      schema: "correction-review-decisions",
      schema_version: 1,
      base_revision: data.base_revision,
      viewer_snapshot_id: data.snapshot_id,
      session_id: data.session_id,
      decisions: [...decisions.values()],
    };
    const blob = new Blob(
      [JSON.stringify(decisionDocument, null, 2) + "\n"],
      { type: "application/json;charset=utf-8" },
    );
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `correction-decisions-${data.session_id}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  });

  render();
})();
