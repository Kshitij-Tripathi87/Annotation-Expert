"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {cvatJobRoute, commandAction} = require("./contract.js");

test("CVAT job routes are dynamic and origin-bound", () => {
  assert.deepEqual(cvatJobRoute("https://app.cvat.ai/tasks/2845121/jobs/4840523"),
    {task_id: 2845121, job_id: 4840523, path: "/tasks/2845121/jobs/4840523"});
  assert.equal(cvatJobRoute("https://app.cvat.ai/tasks/3000001/jobs/5000001?x=1").job_id, 5000001);
  assert.equal(cvatJobRoute("https://app.cvat.ai/tasks/1/jobs/2/").path, "/tasks/1/jobs/2");
  assert.equal(cvatJobRoute("https://app.cvat.ai/tasks/2845121"), null);
  assert.equal(cvatJobRoute("https://evil.example/tasks/1/jobs/2"), null);
});

test("only bounded selected-part commands resolve", () => {
  for (const phrase of ["Track this part through the remaining frames.", "follow this object to the end",
                        "TRACK THE SELECTED PART"]) {
    assert.equal(commandAction(phrase), "track_selected_part");
  }
  for (const phrase of ["track the cube", "delete annotations", "open task 9", ""]) {
    assert.equal(commandAction(phrase), null);
  }
});

test("manifest loads the shared contract on every CVAT job route", () => {
  const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, "manifest.json"), "utf8"));
  assert.deepEqual(manifest.content_scripts[0].matches, ["https://app.cvat.ai/tasks/*/jobs/*"]);
  assert.deepEqual(manifest.content_scripts[0].js, ["contract.js", "panel.js"]);
  assert.deepEqual(manifest.host_permissions, ["http://127.0.0.1:8913/*"]);
  assert.ok(!JSON.stringify(manifest).includes("2845121"));
});

function background(fetch) {
  const listeners = {};
  const calls = [];
  const context = vm.createContext({
    URL, AbortController, crypto: require("node:crypto").webcrypto,
    atob: value => Buffer.from(value, "base64").toString("binary"),
    btoa: value => Buffer.from(value, "binary").toString("base64"),
    fetch,
    chrome: {
      action: {onClicked: {addListener: fn => { listeners.action = fn; }}},
      scripting: {executeScript: args => calls.push(args)},
      runtime: {onMessage: {addListener: fn => { listeners.message = fn; }}},
      tabs: {onRemoved: {addListener: fn => { listeners.removed = fn; }}}
    }
  });
  context.importScripts = file => vm.runInContext(
    fs.readFileSync(path.join(__dirname, file), "utf8"), context, {filename: file});
  vm.runInContext(fs.readFileSync(path.join(__dirname, "background.js"), "utf8"), context,
                  {filename: "background.js"});
  return {listeners, calls};
}

const sender = {url: "https://app.cvat.ai/tasks/2845121/jobs/4840523", tab: {id: 7}};
const token = "test-operator-token-0123456789abcdef";

function response(body, ok = true, status = 200) {
  return Promise.resolve({ok, status, text: async () => JSON.stringify(body)});
}

test("background forwards only authorized message shapes and omits cookies", async () => {
  const requests = [];
  const {listeners} = background((url, options) => {
    requests.push({url, options});
    return response({jobs: []});
  });
  const result = await new Promise(resolve => listeners.message(
    {type: "jobs", token, request_id: "one"}, sender, resolve));
  assert.deepEqual(JSON.parse(JSON.stringify(result)), {jobs: []});
  assert.equal(requests[0].url, "http://127.0.0.1:8913/v1/jobs");
  assert.equal(requests[0].options.credentials, "omit");
  assert.equal(requests[0].options.headers.Authorization, "Bearer " + token);
  const denied = await new Promise(resolve => listeners.message(
    {type: "jobs", token: "", request_id: "two"}, sender, resolve));
  assert.match(denied.error, /token/);
  assert.equal(requests.length, 1);
  const wrongPage = await listeners.message({type: "jobs", token},
    {...sender, url: "https://app.cvat.ai/tasks/2845121"}, () => {});
  assert.equal(wrongPage, false);
});

test("toolbar action and frame endpoint use the current job, not a hard-coded ID", async () => {
  const requests = [];
  const {listeners, calls} = background((url, options) => {
    requests.push(url);
    return response({frame: 0, box: [1, 2, 3, 4]});
  });
  const tab = {id: 9, url: "https://app.cvat.ai/tasks/3000001/jobs/5000001"};
  listeners.action(tab);
  assert.equal(calls.length, 1);
  assert.deepEqual(Array.from(calls[0].files), ["contract.js", "panel.js"]);
  await new Promise(resolve => listeners.message(
    {type: "inspect", token, job_id: "cube-secondary", index: 15, frame: {image: "AA=="},
     request_id: "frame"}, {...sender, url: tab.url, tab}, resolve));
  assert.equal(requests[0], "http://127.0.0.1:8913/v1/jobs/cube-secondary/frames/15");
});

test("switch cancellation aborts outstanding browser worker requests", async () => {
  const {listeners} = background((url, options) => new Promise((resolve, reject) => {
    options.signal.addEventListener("abort", () => reject(Error("Request cancelled")));
  }));
  const outstanding = new Promise(resolve => listeners.message(
    {type: "inspect", token, job_id: "cube-primary", index: 1, frame: {}, request_id: "slow"},
    sender, resolve));
  const cancelled = await new Promise(resolve => listeners.message({type: "cancel"}, sender, resolve));
  assert.equal(cancelled.cancelled, 1);
  assert.match((await outstanding).error, /cancelled/i);
});
