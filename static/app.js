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
    const formError = $("#form-error");
    const covariateRows = $$(".covariate-row");
    const covariateBoxes = $$('input[name="covariates"]');
    const formula = $("#formula-preview");
    const banner = $("#missing-banner");

    const selectedCovariates = () => covariateBoxes.filter((b) => b.checked && !b.disabled).map((b) => b.value);

    const preferredEvent = (levels) => {
      const preferred = ["1", "true", "yes", "y", "event", "dead", "died", "deceased", "positive"];
      return levels.find((l) => preferred.includes(l.toLowerCase())) ?? levels[levels.length - 1];
    };

    const updateTarget = (initial = false) => {
      const meta = byName.get(targetSelect.value);
      eventSelect.innerHTML = "";
      targetHint.classList.remove("text-error");
      targetHint.textContent = "Binary outcome, e.g. 30-day mortality.";

      covariateRows.forEach((row) => {
        const isTarget = row.dataset.column === targetSelect.value;
        row.classList.toggle("is-target", isTarget);
        const box = $('input[name="covariates"]', row);
        box.disabled = isTarget;
        if (isTarget) box.checked = false;
      });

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
      const other = meta.levels.find((l) => l !== eventSelect.value);
      targetHint.textContent = `${eventSelect.value} = event (1), ${other} = non-event (0).`;
    };

    const updateFormula = () => {
      const target = targetSelect.value || "Target";
      const covs = selectedCovariates();
      formula.textContent = `${target} ~ ${covs.length ? covs.join(" + ") : "…"}`;
    };

    let missingRequest = 0;
    const updateMissingBanner = async () => {
      const cols = [targetSelect.value, ...selectedCovariates()].filter(Boolean);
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
          "Choose complete-case filtering to fit the model on the remaining rows, or generate a missingness report.";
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
      updateFormula();
      clearTimeout(debounce);
      debounce = setTimeout(updateMissingBanner, 150);
    };

    targetSelect.addEventListener("change", () => {
      updateTarget();
      refresh();
    });
    eventSelect.addEventListener("change", () => {
      const meta = byName.get(targetSelect.value);
      const other = meta?.levels.find((l) => l !== eventSelect.value);
      targetHint.textContent = `${eventSelect.value} = event (1), ${other} = non-event (0).`;
    });
    covariateBoxes.forEach((box) => box.addEventListener("change", refresh));

    $("#covariate-filter")?.addEventListener("input", (event) => {
      const query = event.target.value.trim().toLowerCase();
      covariateRows.forEach((row) => {
        row.hidden = Boolean(query) && !row.dataset.name.includes(query);
      });
    });

    modelForm.addEventListener("submit", (event) => {
      formError.textContent = "";
      const meta = byName.get(targetSelect.value);
      let message = "";
      if (!meta) message = "Select an outcome column.";
      else if (meta.n_unique !== 2) message = "The outcome must be binary.";
      else if (!selectedCovariates().length) message = "Select at least one covariate.";
      if (message) {
        event.preventDefault();
        formError.textContent = message;
        formError.classList.add("text-error");
        return;
      }
      setLoading($("#fit-button"));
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
    draw("roc-plot", figures.roc, "model1_roc_curve");
    draw("forest-plot", figures.forest, "model1_forest_plot");
  } else if (figures) {
    $$(".plot").forEach((el) => {
      el.innerHTML = '<p class="empty">The plotting library failed to load. Refresh the page to try again.</p>';
    });
  }
})();
