(() => {
    const data = JSON.parse(document.getElementById("review-data").textContent);
    const selections = new Map();
    const panels = Array.from(document.querySelectorAll(".group"));
    panels.forEach(panel => {
        panel.style.setProperty("--preview-width", `${panel.dataset.previewWidth}px`);
        panel.style.setProperty("--preview-height", `${panel.dataset.previewHeight}px`);
    });
    const overview = document.getElementById("overview");
    const downloadButton = document.getElementById("download");

    function show(index) {
        const active = Number.isInteger(index) && index >= 0 && index < panels.length;
        panels.forEach((panel, i) => { panel.hidden = !active || i !== index; });
        overview.hidden = active;
        const title = active ? `Grupo ${index + 1} de ${panels.length}` : "Índice";
        document.getElementById("page-title").textContent = title;
        document.title = title;
        document.querySelectorAll("[data-choose]").forEach(button => {
            const selected = selections.get(Number(button.dataset.group));
            button.setAttribute("aria-pressed", String(selected === Number(button.dataset.choose)));
        });
        downloadButton.textContent = `Descargar selecciones (${selections.size})`;
        window.scrollTo(0, 0);
    }

    function choose(groupIndex, versionIndex) {
        if (!Number.isInteger(groupIndex) || !Number.isInteger(versionIndex)) return;
        const group = data.groups[groupIndex];
        if (!group || !group.versions[versionIndex]) return;
        selections.set(groupIndex, versionIndex);
        show(groupIndex + 1);
    }

    function csvCell(value) {
        return /[",\r\n]/.test(value) ? '"' + value.replace(/"/g, '""') + '"' : value;
    }

    function download() {
        const rows = [data.header];
        data.groups.forEach((group, index) => {
            const member = group.versions[selections.get(index)];
            if (member) rows.push([...group.prefix, "choose_labels", member]);
        });
        const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
        const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
        const link = document.createElement("a");
        link.href = url;
        link.download = data.filename;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    document.addEventListener("click", event => {
        const button = event.target.closest("button");
        if (!button) return;
        if (button === downloadButton) download();
        else if (button.hasAttribute("data-open")) show(Number(button.dataset.open));
        else if (button.hasAttribute("data-choose")) {
            choose(Number(button.dataset.group), Number(button.dataset.choose));
        } else if (button.hasAttribute("data-skip")) {
            const index = Number(button.dataset.skip);
            selections.delete(index);
            show(index + 1);
        }
    });
    document.getElementById("viewer").hidden = false;
    show(-1);
})();
