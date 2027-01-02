import { describe, expect, it } from "vitest";

import { renderReport } from "./render.js";

const payload = "<img src=x onerror=alert(1)>";

function report(overrides = {}) {
  return {
    status: "completed",
    input_filename: payload,
    processed_at: "2027-01-02T00:00:00Z",
    summary: {
      total_images: 1,
      flagged_images: 1,
      max_risk_score: 88,
      highest_verdict: "malicious",
    },
    images: [
      {
        filename: payload,
        format: "PNG",
        dimensions: [10, 20],
        final_risk_score: 88,
        deterministic_score: 70,
        ai_score: 0,
        verdict: "malicious",
        metadata_had_entries: true,
        pixel_threats_detected: true,
        triggered_layers: ["metadata"],
        findings: [
          {
            layer: "metadata",
            severity: "high",
            confidence: 0.9,
            detail: payload,
            evidence_snippet: payload,
          },
        ],
        ai_analysis: {
          used_vision: false,
          categories: ["instruction_override"],
          explanation: payload,
        },
        cleaned_download_url: "https://example.test/cleaned.png",
        cleaned_notice: payload,
        ...overrides,
      },
    ],
  };
}

describe("report rendering", () => {
  it("renders every finding as text without creating injected elements", () => {
    const container = document.createElement("div");
    renderReport(report(), container);

    expect(container.textContent).toContain(payload);
    expect(container.textContent).toContain("instruction_override");
    expect(container.querySelectorAll("article")).toHaveLength(1);
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("a").getAttribute("href")).toBe(
      "https://example.test/cleaned.png",
    );
  });

  it("does not turn non-HTTPS download values into links", () => {
    const container = document.createElement("div");
    renderReport(report({ cleaned_download_url: "javascript:alert(1)" }), container);
    expect(container.querySelector("a")).toBeNull();
  });

  it("renders weak anomaly diagnostics in a collapsed section", () => {
    const container = document.createElement("div");
    const data = report();
    data.diagnostics = [
      {
        code: "low_contrast_anomaly",
        layer: "contrast",
        confidence: 0.4,
        detail: "Diagnostic low-amplitude texture indicator.",
      },
    ];
    renderReport(data, container);
    const details = container.querySelector("details");
    expect(details).not.toBeNull();
    expect(details.open).toBe(false);
    expect(details.textContent).toContain("low_contrast_anomaly");
  });
});