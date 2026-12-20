(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const readJson = (id) => {
    const el = document.getElementById(id);
    if (!el) return null;
    try {
      return JSON.parse(el.textContent);
    } catch {
      return null;
    }
  };

  // ---------------------------------------------------------------- General UI
  $$("[data-dismiss]").forEach((btn) =>
    btn.addEventListener("click", () => btn.closest(".alert")?.remove())
  );

  $$("form[data-confirm]").forEach((form) =>
    form.addEventListener("submit", (event) => {
      if (!window.confirm(form.dataset.confirm)) event.preventDefault();
    })
  );

  $$("select[data-autosubmit]").forEach((select) =>
    select.addEventListener("change", () => select.form.requestSubmit())
  );

  const setLoading = (button) => {
    if (!button || !button.dataset.loading) return;
    button.disabled = true;
    button.classList.add("is-loading");
    button.textContent = button.dataset.loading;
  };

  // Restore buttons when the page is shown from the back/forward cache.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) window.location.reload();
  });

  // ------------------------------------------------------------------ Upload
  const uploadForm = $("#upload-form");
  const fileInput = $("#dataset-input");
  const dropzone = $("#dropzone");
  const allowed = [".csv", ".xlsx", ".xls"];

  if (uploadForm && fileInput && dropzone) {
    const title = $(".dropzone-title", dropzone);

    const onFileChosen = () => {
      const file = fileInput.files[0];
      if (!file) {
        title.textContent = title.dataset.default;
        return;
      }
      const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
      if (!allowed.includes(ext)) {
        title.textContent = `“${file.name}” is not a .csv, .xlsx or .xls file`;
        dropzone.classList.add("is-invalid");
        fileInput.value = "";
        return;
      }
      dropzone.classList.remove("is-invalid");
      title.textContent = file.name;
      setLoading($("#upload-button"));
      uploadForm.submit();
    };

    fileInput.addEventListener("change", onFileChosen);
    ["dragenter", "dragover"].forEach((type) =>
      dropzone.addEventListener(type, (event) => {
        event.preventDefault();
        dropzone.classList.add("is-dragging");
      })
    );
    ["dragleave", "drop"].forEach((type) =>
      dropzone.addEventListener(type, () => dropzone.classList.remove("is-dragging"))
    );
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      if (event.dataTransfer?.files?.length) {
        fileInput.files = event.dataTransfer.files;
        onFileChosen();
      }
    });
    uploadForm.addEventListener("submit", () => setLoading($("#upload-button")));
  }

  // ------------------------------------------------------- Model specification
  const modelForm = $("#model-form");
  const columns = readJson("column-meta") || [];
  const formState = readJson("form-state") || {};

  if (modelForm) {
    const byName = new Map(columns.map((c) => [c.name, c]));
    const targetSelect = $("#target");
    const eventSelect = $("#event_value");
    const targetHint = $("#target-hint");
    const defaultHint = targetHint.innerHTML;
    const formError = $("#form-error");
    const covariateRows = $$("#covariate-list .choice-row");
    const clusterRows = $$("#cluster-list .choice-row");
    const banner = $("#missing-banner");

    const boxOf = (row) => $('input[type="checkbox"]', row);
    const checkedIn = (rows) => rows.map(boxOf).filter((b) => b.checked && !b.disabled).map((b) => b.value);
    const selectedCovariates = () => checkedIn(covariateRows);
    const selectedClusters = () => checkedIn(clusterRows);

    const preferredEvent = (levels) => {
      const preferred = ["1", "true", "yes", "y", "event", "dead", "died", "deceased", "positive"];
      return levels.find((l) => preferred.includes(l.toLowerCase())) ?? levels[levels.length - 1];
    };

    // A column can be the outcome, a confounder or a cluster variable, never two of these.
    const syncAvailability = () => {
      const target = targetSelect.value;
      const covariates = new Set(selectedCovariates());
      const clusters = new Set(selectedClusters());
      const apply = (rows, otherRole) =>
        rows.forEach((row) => {
          const box = boxOf(row);
          const column = row.dataset.column;
          const isTarget = column === target;
          if (isTarget) box.checked = false;
          const unavailable = isTarget || otherRole.has(column) || row.dataset.unlisted === "true";
          box.disabled = unavailable;
          row.classList.toggle("is-unavailable", unavailable);
          row.title = isTarget ? "Selected as the outcome" : otherRole.has(column) ? "Already used in the other model block" : "";
          const ref = $("select", row);
          if (ref) ref.disabled = !box.checked || box.disabled;
        });
      apply(covariateRows, clusters);
      apply(clusterRows, covariates);
    };

    const updateTarget = (initial = false) => {
      const meta = byName.get(targetSelect.value);
      eventSelect.innerHTML = "";
      targetHint.classList.remove("text-error");
      targetHint.innerHTML = defaultHint;

      if (!meta) {
        eventSelect.disabled = true;
        eventSelect.add(new Option("Select an outcome first", ""));
        return;
      }
      if (meta.n_unique !== 2) {
        eventSelect.disabled = true;
        eventSelect.add(new Option("Outcome must be binary", ""));
        targetHint.classList.add("text-error");
        targetHint.textContent = `“${meta.name}” has ${meta.n_unique} distinct values; a binary (two-level) outcome is required.`;
        return;
      }
      eventSelect.disabled = false;
      const wanted = initial && meta.levels.includes(formState.event_value)
        ? formState.event_value
        : preferredEvent(meta.levels);
      meta.levels.forEach((level) => eventSelect.add(new Option(level, level, false, level === wanted)));
      describeEvent();
    };

    const describeEvent = () => {
      const meta = byName.get(targetSelect.value);
      const other = meta?.levels.find((l) => l !== eventSelect.value);
      if (other !== undefined) targetHint.textContent = `${eventSelect.value} = event (1), ${other} = non-event (0).`;
    };

    const updateFormulas = () => {
      const target = targetSelect.value || "y";
      const covariates = selectedCovariates();
      const m1 = `${target} ~ ${covariates.length ? covariates.join(" + ") : "…"}`;
      const clusterTerms = clusterRows
        .filter((row) => boxOf(row).checked && !boxOf(row).disabled)
        .map((row) => `C(${row.dataset.column}, ref=${$("select", row)?.value ?? "?"})`);
      $("#formula-m1").textContent = m1;
      $("#formula-m2").textContent = `${m1} + ${clusterTerms.length ? clusterTerms.join(" + ") : "…"}`;
    };

    let missingRequest = 0;
    const updateMissingBanner = async () => {
      const cols = [targetSelect.value, ...selectedCovariates(), ...selectedClusters()].filter(Boolean);
      const requestId = ++missingRequest;
      if (!cols.length) {
        banner.hidden = true;
        return;
      }
      const params = new URLSearchParams();
      cols.forEach((c) => params.append("col", c));
      try {
        const response = await fetch(`api/missingness?${params}`, { headers: { Accept: "application/json" } });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (requestId !== missingRequest) return;
        if (!data.rows_with_missing) {
          banner.hidden = true;
          return;
        }
        $("#missing-banner-text").textContent =
          ` ${data.rows_with_missing.toLocaleString()} of ${data.n_rows.toLocaleString()} rows ` +
          `(${data.pct_rows_with_missing.toFixed(1)}%) have at least one missing value. ` +
          "Complete-case filtering fits both models on the remaining rows; or generate a missingness report.";
        const list = $("#missing-banner-list");
        list.innerHTML = "";
        data.per_column.forEach((c) => {
          const li = document.createElement("li");
          li.textContent = `${c.name}: ${c.n_missing.toLocaleString()} missing (${c.pct_missing.toFixed(1)}%)`;
          list.appendChild(li);
        });
        banner.hidden = false;
      } catch (error) {
        console.warn("Missingness check failed", error);
      }
    };

    let debounce;
    const refresh = () => {
      syncAvailability();
      updateFormulas();
      clearTimeout(debounce);
      debounce = setTimeout(updateMissingBanner, 150);
    };

    targetSelect.addEventListener("change", () => {
      updateTarget();
      refresh();
    });
    eventSelect.addEventListener("change", describeEvent);
    [...covariateRows, ...clusterRows].forEach((row) => {
      boxOf(row).addEventListener("change", refresh);
      $("select", row)?.addEventListener("change", updateFormulas);
    });

    $$(".column-filter").forEach((input) =>
      input.addEventListener("input", () => {
        const query = input.value.trim().toLowerCase();
        $$(".choice-row", $(input.dataset.target)).forEach((row) => {
          row.hidden = Boolean(query) && !row.dataset.name.includes(query);
        });
      })
    );

    modelForm.addEventListener("submit", (event) => {
      formError.textContent = "";
      const meta = byName.get(targetSelect.value);
      let message = "";
      if (!meta) message = "Select the dependent variable.";
      else if (meta.n_unique !== 2) message = "The dependent variable must be binary.";
      else if (!selectedCovariates().length) message = "Select at least one baseline confounder.";
      else if (!selectedClusters().length) message = "Select at least one phenotype cluster variable.";
      if (message) {
        event.preventDefault();
        formError.textContent = message;
        formError.classList.add("text-error");
        return;
      }
      setLoading($("#fit-button"));
    });

    clusterRows.forEach((row) => {
      if (boxOf(row).disabled) row.dataset.unlisted = "true";
    });
    updateTarget(true);
    refresh();
  }

  // ------------------------------------------------------------------- Plots
  const figures = readJson("figure-data");
  if (figures && window.Plotly) {
    const config = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
      toImageButtonOptions: { format: "png", scale: 2 },
    };
    const draw = (id, figure, filename) => {
      const el = document.getElementById(id);
      if (!el || !figure) return;
      window.Plotly.newPlot(el, figure.data, figure.layout, {
        ...config,
        toImageButtonOptions: { ...config.toImageButtonOptions, filename },
      });
    };
    draw("roc-plot", figures.roc, "stage2_roc_comparison");
    draw("forest-plot", figures.forest, "stage2_forest_plot");
  } else if (figures) {
    $$(".plot").forEach((el) => {
      el.innerHTML = '<p class="empty">The plotting library failed to load. Refresh the page to try again.</p>';
    });
  }
})();
