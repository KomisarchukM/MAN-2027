import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createJob, pollJob, uploadToS3 } from "./api.js";

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("api client", () => {
  beforeEach(() => {
    vi.stubEnv("VITE_API_URL", "https://api.example.test");
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("creates a job with the passcode and JSON body", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ job_id: "job" }));
    vi.stubGlobal("fetch", fetchMock);

    await createJob(
      { filename: "a.png", contentType: "image/png", sizeBytes: 10 },
      "secret",
    );

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("https://api.example.test/api/jobs");
    expect(init.method).toBe("POST");
    expect(init.headers["X-Demo-Passcode"]).toBe("secret");
    expect(JSON.parse(init.body)).toEqual({
      filename: "a.png",
      content_type: "image/png",
      size_bytes: 10,
    });
  });

  it("appends the file after all presigned fields", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["abc"], "a.png", { type: "image/png" });

    await uploadToS3(
      { url: "https://s3.example.test/", fields: { key: "key", policy: "policy" } },
      file,
    );

    const form = fetchMock.mock.calls[0][1].body;
    expect([...form.keys()]).toEqual(["key", "policy", "file"]);
    expect(form.get("file").name).toBe("a.png");
  });

  it("surfaces API errors with status and code", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse({ error: "Missing or invalid demo passcode.", code: "unauthorized" }, 401),
      ),
    );

    await expect(
      createJob(
        { filename: "a.png", contentType: "image/png", sizeBytes: 10 },
        "wrong",
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });
  });

  it("polls until a completed report is returned", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ status: "completed", summary: {}, images: [] }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onStatus = vi.fn();

    const report = await pollJob({
      date: "2027-01-02",
      jobId: "00000000-0000-0000-0000-000000000000",
      passcode: "secret",
      onStatus,
      intervalMs: 1,
      timeoutMs: 100,
    });

    expect(report.status).toBe("completed");
    expect(onStatus).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledOnce();
  });
});