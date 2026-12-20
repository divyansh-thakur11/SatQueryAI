/**
 * client.js — API communication layer.
 *
 * All fetch calls live here. React components call these functions and
 * never access `fetch` directly. This makes it trivial to swap the base
 * URL, add auth headers, or mock responses in tests.
 */

// In dev, the Vite proxy forwards /api and /health to localhost:8000.
// In production, set VITE_API_URL to the backend's base URL.
const BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

/**
 * Upload an image file to the backend.
 * @param {File} file
 * @returns {Promise<{image_id: string, filename: string, url: string, size_bytes: number}>}
 */
export async function uploadImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${BASE_URL}/api/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || `Upload failed (HTTP ${res.status})`);
  }

  return res.json();
}

/**
 * Send a natural-language query about an uploaded image.
 * @param {string} imageId
 * @param {string} query
 * @returns {Promise<{answer: string, query_type: string, confidence: null|number, detections: any[], metadata: object}>}
 */
export async function queryImage(input, query, personalization = null) {
  let bodyPayload = {};
  if (typeof input === "string") {
    bodyPayload = { image_id: input, query };
  } else if (Array.isArray(input)) {
    bodyPayload = { image_ids: input, query };
  } else if (input && typeof input === "object") {
    if (input.image_ids && input.image_ids.length > 0) {
      bodyPayload = {
        image_ids: input.image_ids,
        input_type: input.input_type || (input.mode === "cross_modal" ? "CROSS_MODAL" : "BI_TEMPORAL"),
        query,
      };
      if (input.asset_metadata) {
        bodyPayload.asset_metadata = input.asset_metadata;
      }
      if (input.task_hint) {
        bodyPayload.task_hint = input.task_hint;
      }
    } else if (input.image_id) {
      bodyPayload = { image_id: input.image_id, query };
      if (input.asset_metadata) {
        bodyPayload.asset_metadata = input.asset_metadata;
      }
      if (input.task_hint) {
        bodyPayload.task_hint = input.task_hint;
      }
    } else {
      bodyPayload = { ...input, query };
    }
  }

  if (personalization) {
    bodyPayload.personalization = personalization;
  }

  const res = await fetch(`${BASE_URL}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(bodyPayload),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Query failed" }));
    throw new Error(err.detail || `Query failed (HTTP ${res.status})`);
  }

  return res.json();
}

/**
 * Construct the URL to display an uploaded image.
 * @param {string} imageId
 * @returns {string}
 */
export function imageUrl(imageId) {
  return `${BASE_URL}/api/images/${imageId}`;
}

/**
 * Construct the URL to display a generated output artifact (such as a change mask).
 * @param {string} filenameOrUrl
 * @returns {string}
 */
export function outputUrl(filenameOrUrl) {
  if (!filenameOrUrl) return "";
  if (filenameOrUrl.startsWith("http")) return filenameOrUrl;
  if (filenameOrUrl.startsWith("/api/")) return `${BASE_URL}${filenameOrUrl}`;
  return `${BASE_URL}/api/outputs/${filenameOrUrl}`;
}

/**
 * Check backend health.
 * @returns {Promise<{status: string, provider: string}>}
 */
export async function checkHealth() {
  const res = await fetch(`${BASE_URL}/health`);
  return res.json();
}

/**
 * Download an auditable analysis report in JSON or PDF format.
 * @param {object} payload - { query, response, format, asset_info }
 * @param {string} format - "pdf" or "json"
 * @returns {Promise<Blob>}
 */
export async function downloadReport(payload, format = "pdf") {
  const res = await fetch(`${BASE_URL}/api/report?format=${format}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, format }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Report generation failed" }));
    throw new Error(err.detail || `Report download failed (HTTP ${res.status})`);
  }

  return res.blob();
}
