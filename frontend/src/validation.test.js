import { describe, expect, it } from "vitest";

import { extensionOf, LIMITS, validateFile } from "./validation.js";

const file = (name, size = 10) => ({ name, size });

describe("file validation", () => {
  it("reads extensions case-insensitively", () => {
    expect(extensionOf("PHOTO.HEIC")).toBe("heic");
    expect(extensionOf("archive.ZIP")).toBe("zip");
    expect(extensionOf("no-extension")).toBe("");
  });

  it("gives HEIC and RAR conversion hints", () => {
    expect(validateFile(file("photo.heic")).message).toMatch(/convert/i);
    expect(validateFile(file("archive.rar")).message).toMatch(/zip/i);
  });

  it("rejects unsupported, empty, and oversized files", () => {
    expect(validateFile(file("program.exe")).ok).toBe(false);
    expect(validateFile(file("empty.png", 0)).ok).toBe(false);
    expect(validateFile(file("large.png", LIMITS.image + 1)).ok).toBe(false);
    expect(validateFile(file("large.zip", LIMITS.zip + 1)).ok).toBe(false);
  });

  it("accepts supported files within the limits", () => {
    expect(validateFile(file("image.png", LIMITS.image)).ok).toBe(true);
    expect(validateFile(file("archive.zip", LIMITS.zip)).ok).toBe(true);
  });
});