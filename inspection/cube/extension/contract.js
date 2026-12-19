"use strict";

const CVAT_ORIGIN = "https://app.cvat.ai";
const COMMAND_PHRASES = {
  "track this part through the remaining frames": "Track this part through the remaining frames.",
  "follow this object to the end": "Follow this object to the end.",
  "track the selected part": "Track the selected part."
};

function cvatJobRoute(value) {
  try {
    const url = new URL(value, CVAT_ORIGIN);
    if (url.origin !== CVAT_ORIGIN) return null;
    const match = /^\/tasks\/(\d+)\/jobs\/(\d+)\/?$/.exec(url.pathname);
    if (!match) return null;
    return {task_id: Number(match[1]), job_id: Number(match[2]), path: url.pathname.replace(/\/$/, "")};
  } catch (_) {
    return null;
  }
}

function normalizeCommand(value) {
  return typeof value === "string"
    ? value.trim().toLowerCase().replace(/\s+/g, " ").replace(/[.!?]+$/, "")
    : "";
}

function commandAction(value) {
  return Object.hasOwn(COMMAND_PHRASES, normalizeCommand(value)) ? "track_selected_part" : null;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {CVAT_ORIGIN, COMMAND_PHRASES, cvatJobRoute, normalizeCommand, commandAction};
}
