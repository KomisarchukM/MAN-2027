export const LIMITS = {
  image: 15 * 1024 * 1024,
  zip: 25 * 1024 * 1024,
};

const IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg"]);

export function extensionOf(filename) {
  const index = filename.lastIndexOf(".");
  return index < 0 ? "" : filename.slice(index + 1).toLowerCase();
}

export function validateFile(file) {
  const extension = extensionOf(file.name);
  if (["heic", "heif"].includes(extension)) {
    return { ok: false, message: "HEIC/HEIF is not supported. Convert to JPG or PNG first." };
  }
  if (extension === "rar") {
    return { ok: false, message: "RAR is not supported. Repack the files as a ZIP archive." };
  }
  if (!IMAGE_EXTENSIONS.has(extension) && extension !== "zip") {
    return { ok: false, message: "Unsupported file type. Use PNG, JPG, JPEG, or ZIP." };
  }
  if (file.size <= 0) {
    return { ok: false, message: "The selected file is empty." };
  }
  const limit = extension === "zip" ? LIMITS.zip : LIMITS.image;
  if (file.size > limit) {
    const mib = Math.round(limit / (1024 * 1024));
    return { ok: false, message: `This file exceeds the ${mib} MB limit.` };
  }
  return { ok: true, extension, limit };
}