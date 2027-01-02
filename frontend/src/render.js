export function element(tag, { className, text, attrs } = {}) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = String(text);
  }
  if (attrs) {
    for (const [name, value] of Object.entries(attrs)) {
      node.setAttribute(name, value);
    }
  }
  return node;
}

export function clear(node) {
  node.replaceChildren();
}

function verdictBadge(verdict) {
  const known = ["clean", "suspicious", "malicious", "needs_review"];
  const value = known.includes(verdict) ? verdict : "needs_review";
  return element("span", {
    className: `badge badge-${value}`,
    text: value.replace("_", " "),
  });
}

function stat(label, value) {
  const wrapper = element("div", { className: "stat" });
  wrapper.append(
    element("span", { className: "stat-label", text: label }),
    element("span", { className: "stat-value", text: value }),
  );
  return wrapper;
}

function yesNo(value) {
  return value ? "Yes" : "No";
}

function renderFindings(findings) {
  const section = element("section");
  section.append(element("h3", { text: `Findings (${findings.length})` }));
  if (!findings.length) {
    section.append(element("p", { className: "muted", text: "No findings." }));
    return section;
  }

  const list = element("ul", { className: "findings" });
  for (const finding of findings) {
    const item = element("li");
    item.append(
      element("strong", { text: finding.layer || "unknown" }),
      element("div", {
        className: "finding-meta",
        text: `Severity: ${finding.severity || "unknown"} · Confidence: ${Math.round(
          Number(finding.confidence || 0) * 100,
        )}%`,
      }),
      element("div", { text: finding.detail || "" }),
    );
    if (finding.evidence_snippet) {
      item.append(
        element("pre", {
          className: "evidence",
          text: finding.evidence_snippet,
        }),
      );
    }
    list.append(item);
  }
  section.append(list);
  return section;
}

function renderImage(image) {
  const article = element("article", { className: "card" });

  const head = element("div", { className: "image-head" });
  head.append(
    element("h2", { text: image.filename || "Image" }),
    verdictBadge(image.verdict || "needs_review"),
  );

  const scores = element("div", { className: "score-grid" });
  scores.append(
    stat("Final risk", `${image.final_risk_score ?? 0}/100`),
    stat("Deterministic", `${image.deterministic_score ?? 0}/100`),
    stat("AI score", `${image.ai_score ?? 0}/100`),
    stat("Verdict", image.verdict || "unknown"),
  );

  const details = element("div", { className: "score-grid" });
  details.append(
    stat("Format", image.format || "unknown"),
    stat(
      "Dimensions",
      Array.isArray(image.dimensions)
        ? `${image.dimensions[0]} × ${image.dimensions[1]}`
        : "unknown",
    ),
    stat("Metadata found", yesNo(image.metadata_had_entries)),
    stat("Pixel threats", yesNo(image.pixel_threats_detected)),
  );

  const layers = element("div");
  layers.append(element("h3", { text: "Triggered layers" }));
  const layerList = Array.isArray(image.triggered_layers)
    ? image.triggered_layers
    : [];
  if (!layerList.length) {
    layers.append(element("span", { className: "muted", text: "None" }));
  } else {
    for (const layer of layerList) {
      layers.append(element("span", { className: "chip", text: layer }));
    }
  }

  const analysis = image.ai_analysis || {};
  const ai = element("section");
  ai.append(element("h3", { text: "AI analysis" }));
  ai.append(
    element("p", {
      text: `Used vision: ${yesNo(analysis.used_vision)}`,
    }),
    element("p", {
      text: `Categories: ${
        Array.isArray(analysis.categories) && analysis.categories.length
          ? analysis.categories.join(", ")
          : "None"
      }`,
    }),
    element("p", { text: analysis.explanation || "No AI explanation." }),
  );

  article.append(head, scores, details, layers, renderFindings(image.findings || []), ai);

  if (image.pixel_threats_detected) {
    const warning = element("div", { className: "warning" });
    warning.append(
      element("strong", { text: "Visual/pixel payloads remain in this file." }),
      element("p", {
        text: "The download removes metadata only; it does not erase hidden pixels.",
      }),
    );
    article.append(warning);
  }

  if (typeof image.cleaned_download_url === "string") {
    try {
      const url = new URL(image.cleaned_download_url);
      if (url.protocol === "https:") {
        const link = element("a", {
          className: "primary download",
          text: "Download metadata-cleaned image",
          attrs: { href: url.href, rel: "noopener" },
        });
        article.append(link);
      }
    } catch {
      // Ignore malformed URLs rather than injecting them into the page.
    }
  }
  if (image.cleaned_notice) {
    article.append(element("p", { className: "muted", text: image.cleaned_notice }));
  }
  return article;
}

function renderDiagnostics(diagnostics) {
  const details = element("details", { className: "card" });
  details.append(
    element("summary", {
      text: `Technical diagnostics (${diagnostics.length})`,
    }),
  );
  const list = element("ul", { className: "findings" });
  for (const item of diagnostics) {
    const entry = element("li");
    entry.append(
      element("strong", { text: item.code || item.layer || "diagnostic" }),
      element("div", {
        className: "finding-meta",
        text: `${item.layer || "unknown"} · Confidence: ${Math.round(
          Number(item.confidence || 0) * 100,
        )}%`,
      }),
      element("div", { text: item.detail || "" }),
    );
    if (item.evidence_snippet) {
      entry.append(
        element("pre", { className: "evidence", text: item.evidence_snippet }),
      );
    }
    list.append(entry);
  }
  details.append(list);
  return details;
}

export function renderReport(report, container) {
  clear(container);
  if (report.status === "failed") {
    container.append(
      element("div", {
        className: "card error",
        text: report.error || "The scan failed.",
      }),
    );
    return;
  }

  const summary = report.summary || {};
  const overview = element("section", { className: "card" });
  overview.append(element("h2", { text: "Scan report" }));
  overview.append(
    element("p", {
      className: "muted",
      text: `${report.input_filename || "Upload"} · ${report.processed_at || ""}`,
    }),
  );
  const stats = element("div", { className: "summary-grid" });
  stats.append(
    stat("Total images", summary.total_images ?? 0),
    stat("Flagged images", summary.flagged_images ?? 0),
    stat("Max risk", `${summary.max_risk_score ?? 0}/100`),
    stat("Highest verdict", summary.highest_verdict || "unknown"),
  );
  overview.append(stats);
  container.append(overview);

  const images = Array.isArray(report.images) ? report.images : [];
  for (const image of images) {
    container.append(renderImage(image));
  }
  if (Array.isArray(report.diagnostics) && report.diagnostics.length) {
    container.append(renderDiagnostics(report.diagnostics));
  }
}

export function renderError(message, container) {
  clear(container);
  container.append(element("div", { className: "card error", text: message }));
}