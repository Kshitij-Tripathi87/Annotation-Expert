"use strict";
importScripts("contract.js");

const pending = new Map();

chrome.action.onClicked.addListener(tab => {
  if (cvatJobRoute(tab.url || "")) {
    chrome.scripting.executeScript({target: {tabId: tab.id}, files: ["contract.js", "panel.js"]});
  }
});

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (!cvatJobRoute(sender.url || "") || !msg || typeof msg.type !== "string") return false;
  if (msg.type === "cancel") {
    let count = 0;
    for (const [id, item] of pending) {
      if (item.tabId === sender.tab.id) {
        item.controller.abort();
        pending.delete(id);
        count++;
      }
    }
    reply({cancelled: count});
    return false;
  }
  if (!["jobs", "job", "context", "inspect", "speech", "run"].includes(msg.type)) return false;
  if (typeof msg.token !== "string" || !msg.token) {
    reply({error: "Enter your assigned operator token"});
    return false;
  }

  const speech = msg.type === "speech";
  let method = "GET", path = "", body;
  if (msg.type === "jobs") path = "/v1/jobs";
  else if (msg.type === "job") path = "/v1/jobs/" + encodeURIComponent(msg.job_id);
  else if (msg.type === "run") path = "/v1/runs/" + encodeURIComponent(msg.run_id);
  else if (msg.type === "context") {
    method = "POST"; path = "/v1/contexts";
    body = JSON.stringify({job_id: msg.job_id, config_digest: msg.config_digest});
  } else if (msg.type === "inspect") {
    method = "POST";
    path = "/v1/jobs/" + encodeURIComponent(msg.job_id) + "/frames/" + encodeURIComponent(msg.index);
    body = JSON.stringify(msg.frame);
  } else if (speech) {
    method = "POST"; path = "/v1/speech";
    body = Uint8Array.from(atob(msg.wav), c => c.charCodeAt(0));
  }

  const id = String(msg.request_id || crypto.randomUUID());
  const controller = new AbortController();
  pending.set(id, {controller, tabId: sender.tab.id});
  fetch("http://127.0.0.1:8913" + path, {
    method,
    redirect: "error",
    credentials: "omit",                       // never forward CVAT cookies to the worker
    cache: "no-store",
    signal: controller.signal,
    headers: {
      "Content-Type": speech ? "audio/wav" : "application/json",
      Authorization: "Bearer " + msg.token
    },
    body
  }).then(async response => {
    const text = await response.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_) { /* visible generic error below */ }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "";
      throw Error("Worker HTTP " + response.status + (detail ? " · " + detail : ""));
    }
    return data;
  }).then(reply).catch(error => reply({error: error.message})).finally(() => pending.delete(id));
  return true;
});

chrome.tabs.onRemoved.addListener(tabId => {
  for (const [id, item] of pending) {
    if (item.tabId === tabId) {
      item.controller.abort();
      pending.delete(id);
    }
  }
});
