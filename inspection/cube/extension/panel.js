(() => {
  "use strict";
  const initialRoute = cvatJobRoute(location.href);
  if (!initialRoute || document.querySelector("#cube-inspection")) return;

  const host = document.createElement("aside");
  host.id = "cube-inspection";
  host.style.cssText = "position:fixed;right:8px;bottom:8px;width:min(540px,92vw);z-index:2147483647";
  document.body.append(host);
  const root = host.attachShadow({mode: "closed"});
  root.innerHTML = `<style>
    section{background:white;color:#161616;padding:12px;border:1px solid #777;font:14px system-ui;max-height:92vh;overflow:auto}
    canvas{width:100%;touch-action:none;border:1px solid #bbb}input,select,button{font:inherit;margin:2px}
    input[type=password]{width:19em}select{max-width:32em}#cmd{width:95%;min-height:2.5em}
    #meta,#identity{color:#444}.error{color:#a00000;font-weight:600}.ok{color:#075}
  </style><section>
    <button id="close">Close</button> <b>Inspection assistant</b>
    <p id="connection">Not connected</p>
    <label>Assigned operator token <input type="password" id="token" autocomplete="off"></label>
    <button id="connect">Connect</button>
    <p id="identity" role="status"></p>
    <label>Approved inspection job <select id="jobs" disabled><option value="">Connect first</option></select></label>
    <p id="meta">Open an administrator-approved CVAT job.</p>
    <label>Starting frame <input id="start" type="number" disabled></label>
    <p>Draw a box around the selected part. Proposals are read-only; nothing is written to CVAT.</p>
    <canvas width="640" height="480"></canvas>
    <label>Command<br><textarea id="cmd" placeholder="Track this part through the remaining frames."></textarea></label>
    <button id="mic">Record command</button>
    <button id="run" disabled>Confirm command &amp; run</button>
    <p>Speech and typed text are reviewed here before running. Correct the transcript if needed.</p>
    <label id="review" hidden>Review frame <input id="slide" type="range" min="0" value="0"><output></output></label>
    <p id="status" role="status"></p><p id="alert" role="alert" class="error"></p>
  </section>`;

  const el = selector => root.querySelector(selector);
  const canvas = el("canvas"), ctx = canvas.getContext("2d");
  let path = initialRoute.path, generation = 0, controller = new AbortController();
  let jobsPayload = null, selected = null, startFrame = null, seed = null, startPoint = null;
  let first = null, busy = false, identityBlocked = false, runContext = null, reviewed = [];
  let rec = null, recordingStream = null, requestCounter = 0;

  function say(text, error = false) {
    el("#alert").textContent = error ? text : "";
    el("#status").textContent = error ? "" : text;
  }
  function send(type, payload = {}) {
    return chrome.runtime.sendMessage({type, request_id: `${generation}:${++requestCounter}`, ...payload});
  }
  function cancelRequests() {
    try { chrome.runtime.sendMessage({type: "cancel", request_id: `cancel:${++requestCounter}`}).catch(() => {}); }
    catch (_) { /* extension context closing */ }
  }
  function current(gen) { return gen === generation && host.isConnected; }
  function resetBitmap() {
    if (first) first.close();
    first = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
  function invalidate() {
    generation++;
    controller.abort();
    controller = new AbortController();
    cancelRequests();
    if (rec && rec.state === "recording") rec.stop();
    if (recordingStream) recordingStream.getTracks().forEach(track => track.stop());
    rec = null;
    recordingStream = null;
    resetBitmap();
    selected = null;
    startFrame = null;
    seed = null;
    startPoint = null;
    runContext = null;
    reviewed = [];
    busy = false;
    el("#cmd").value = "";
    el("#run").disabled = true;
    el("#review").hidden = true;
    el("#start").disabled = true;
    return generation;
  }
  function close() {
    clearInterval(timer);
    invalidate();
    host.remove();
  }
  el("#close").onclick = close;

  function selectedRouteMatches(job) {
    const route = cvatJobRoute(location.href);
    return route && route.task_id === job.task_id && route.job_id === job.job_id;
  }
  function draw(picture, box) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(picture, 0, 0, canvas.width, canvas.height);
    if (box) {
      ctx.strokeStyle = "#00aaff";
      ctx.lineWidth = 3;
      ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
    }
  }
  function point(event) {
    const bounds = canvas.getBoundingClientRect();
    return [
      Math.round(Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width)) * canvas.width),
      Math.round(Math.min(1, Math.max(0, (event.clientY - bounds.top) / bounds.height)) * canvas.height)
    ];
  }
  function rectangle(end) {
    return [Math.min(startPoint[0], end[0]), Math.min(startPoint[1], end[1]),
            Math.max(startPoint[0], end[0]), Math.max(startPoint[1], end[1])];
  }
  async function image(job, index, gen) {
    if (!current(gen) || !selectedRouteMatches(job)) throw Error("The open CVAT task/job changed");
    const response = await fetch(`/api/tasks/${job.task_id}/data?type=frame&quality=original&number=${index}`, {
      credentials: "same-origin", redirect: "error", signal: controller.signal
    });
    if (!response.ok) {
      if ([401, 403].includes(response.status)) throw Error(`CVAT session expired or frame forbidden (HTTP ${response.status})`);
      throw Error("CVAT frame HTTP " + response.status);
    }
    return response.blob();
  }
  async function blobBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  async function selectJob(jobId, requestedStart = null) {
    const gen = invalidate();
    const job = jobsPayload && jobsPayload.jobs.find(item => item.id === jobId);
    el("#jobs").value = job ? job.id : "";
    if (!job || identityBlocked) return;
    selected = job;
    el("#meta").textContent = `${job.display_name} · Task ${job.task_id} · Job ${job.job_id} · Frames ${job.frame_start}–${job.frame_end} · ${job.source_id}`;
    if (!selectedRouteMatches(job)) {
      say(`Open task ${job.task_id}, job ${job.job_id} in CVAT. The selected registry job must match the open route.`, true);
      return;
    }
    const start = requestedStart === null ? job.frame_start : Number(requestedStart);
    if (!Number.isInteger(start) || start < job.frame_start || start > job.frame_end) {
      say(`Starting frame must be inside ${job.frame_start}–${job.frame_end}.`, true);
      return;
    }
    startFrame = start;
    el("#start").min = job.frame_start;
    el("#start").max = job.frame_end;
    el("#start").value = start;
    el("#start").disabled = false;
    try {
      const detail = await send("job", {token: el("#token").value, job_id: job.id});
      if (!current(gen)) return;
      if (!detail || detail.error) throw Error(detail && detail.error || "Could not read the authorized job");
      if (detail.task_id !== job.task_id || detail.job_id !== job.job_id ||
          detail.source_digest !== job.source_digest || detail.config_digest !== jobsPayload.config_digest) {
        throw Error("Job configuration changed; reconnect and review the approved job again");
      }
      const context = await send("context", {token: el("#token").value, job_id: job.id,
                                            config_digest: jobsPayload.config_digest});
      if (!current(gen)) return;
      if (!context || context.error) throw Error(context && context.error || "Could not create the selection context");
      runContext = context;                         // selecting B now invalidates outstanding A requests server-side
      const blob = await image(job, start, gen);
      const picture = await createImageBitmap(blob);
      if (!current(gen)) { picture.close(); return; }
      resetBitmap();
      first = picture;
      canvas.width = picture.width;
      canvas.height = picture.height;
      draw(first, null);
      say(`Actual frame ${start} loaded · ${picture.width}×${picture.height}. Draw a selection.`);
    } catch (error) {
      if (current(gen)) say(error.message, true);
    }
  }

  el("#jobs").onchange = () => selectJob(el("#jobs").value);
  el("#start").onchange = () => {
    if (selected) selectJob(selected.id, Number(el("#start").value));
  };
  el("#cmd").oninput = () => { if (runContext && runContext.run_id) runContext = null; };

  async function chooseRouteJob() {
    const route = cvatJobRoute(location.href);
    const match = jobsPayload && jobsPayload.jobs.find(job =>
      route && job.task_id === route.task_id && job.job_id === route.job_id);
    if (match) {
      await selectJob(match.id);
    } else {
      invalidate();
      el("#jobs").value = "";
      el("#meta").textContent = "This CVAT task/job is not in your approved registry.";
      say("This job is not authorized for your operator. Select an approved route; the assistant will not run here.", true);
    }
  }

  el("#connect").onclick = async () => {
    const token = el("#token").value;
    if (!token) { say("Enter your individually assigned operator token.", true); return; }
    const gen = invalidate();
    jobsPayload = null;
    identityBlocked = false;
    el("#jobs").disabled = true;
    el("#identity").textContent = "";
    el("#identity").className = "";
    el("#connection").textContent = "Connecting…";
    try {
      const output = await send("jobs", {token});
      if (!current(gen)) return;
      if (!output || output.error) throw Error(output && output.error || "Worker unavailable");
      if (!Array.isArray(output.jobs)) throw Error("Worker returned an invalid approved-job list");
      jobsPayload = output;
      const select = el("#jobs");
      select.innerHTML = "";
      if (!output.jobs.length) throw Error("No enabled inspection jobs are assigned to this operator");
      for (const job of output.jobs) {
        const option = document.createElement("option");
        option.value = job.id;
        option.textContent = `${job.display_name} · Task ${job.task_id} · Job ${job.job_id}`;
        select.append(option);
      }
      select.disabled = false;
      el("#connection").textContent = `Connected · CVAT Cloud · ${output.operator_id}`;
      try {
        const response = await fetch("/api/users/self", {credentials: "same-origin", redirect: "error", signal: controller.signal});
        if ([401, 403].includes(response.status)) throw Error("CVAT session expired; sign in again before running");
        if (response.ok) {
          const user = await response.json();
          const identities = [user.id, user.username].filter(value => value !== undefined && value !== null).map(String);
          if (!identities.includes(String(output.cvat_user_id))) {
            identityBlocked = true;
            select.disabled = true;
            el("#identity").textContent = `CVAT user mismatch — execution blocked`;
            el("#identity").className = "error";
            throw Error(`Signed-in CVAT user does not match the registry identity ${output.cvat_user_id}`);
          }
          el("#identity").textContent = `Signed-in operator verified · CVAT user ${output.cvat_user_id}`;
          el("#identity").className = "ok";
        } else {
          el("#identity").textContent = `CVAT identity unavailable (HTTP ${response.status}); using restricted trial principal ${output.operator_id}`;
        }
      } catch (error) {
        if (identityBlocked || /expired/.test(error.message)) throw error;
        el("#identity").textContent = `CVAT identity could not be verified; using restricted trial principal ${output.operator_id}`;
      }
      if (!current(gen)) return;
      await chooseRouteJob();
    } catch (error) {
      if (current(gen)) {
        el("#connection").textContent = "Connection or authorization failed";
        say(error.message, true);
      }
    }
  };

  canvas.onpointerdown = event => {
    if (!busy && first && event.button === 0) {
      startPoint = point(event);
      canvas.setPointerCapture(event.pointerId);
      draw(first, null);
    }
  };
  canvas.onpointermove = event => { if (startPoint) draw(first, rectangle(point(event))); };
  canvas.onpointercancel = () => { startPoint = null; if (first) draw(first, seed); };
  canvas.onpointerup = event => {
    if (!startPoint || !first) return;
    const box = rectangle(point(event));
    startPoint = null;
    if (box[0] === box[2] || box[1] === box[3]) {
      seed = null;
      say("Draw a genuine, non-empty box inside the actual frame.", true);
    } else {
      seed = box;
      if (runContext && runContext.run_id) runContext = null;  // a new selection after a run is a new run
      say(`Selection ${box.join(", ")} on frame ${startFrame}. Review the command, then confirm to run.`);
    }
    draw(first, seed);
    el("#run").disabled = !seed;
  };

  async function wavFromRecording(blob) {
    const context = new AudioContext();
    try {
      const decoded = await context.decodeAudioData(await blob.arrayBuffer());
      if (decoded.duration < 0.1 || decoded.duration > 10) throw Error("Record a command between 0.1 and 10 seconds.");
      const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
      const source = offline.createBufferSource();
      source.buffer = decoded;
      source.connect(offline.destination);
      source.start();
      const samples = (await offline.startRendering()).getChannelData(0);
      const output = new DataView(new ArrayBuffer(44 + samples.length * 2));
      const tag = (offset, value) => Array.from(value).forEach((char, i) => output.setUint8(offset + i, char.charCodeAt(0)));
      tag(0, "RIFF"); output.setUint32(4, 36 + samples.length * 2, true); tag(8, "WAVE");
      tag(12, "fmt "); output.setUint32(16, 16, true); output.setUint16(20, 1, true);
      output.setUint16(22, 1, true); output.setUint32(24, 16000, true);
      output.setUint32(28, 32000, true); output.setUint16(32, 2, true); output.setUint16(34, 16, true);
      tag(36, "data"); output.setUint32(40, samples.length * 2, true);
      samples.forEach((value, i) => output.setInt16(44 + i * 2, Math.max(-1, Math.min(1, value)) * 32767, true));
      return output.buffer;
    } finally {
      await context.close();
    }
  }

  el("#mic").onclick = async () => {
    if (rec && rec.state === "recording") { rec.stop(); return; }
    if (!selected || identityBlocked) { say("Connect and select the open approved job first.", true); return; }
    const gen = generation;
    try {
      recordingStream = await navigator.mediaDevices.getUserMedia({audio: true});
      if (!current(gen)) { recordingStream.getTracks().forEach(track => track.stop()); return; }
      const recorder = new MediaRecorder(recordingStream);
      rec = recorder;
      const parts = [];
      const timeout = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 8000);
      recorder.ondataavailable = event => parts.push(event.data);
      recorder.onstop = async () => {
        clearTimeout(timeout);
        if (recordingStream) recordingStream.getTracks().forEach(track => track.stop());
        recordingStream = null;
        el("#mic").textContent = "Record command";
        try {
          if (!current(gen)) return;
          const wav = new Uint8Array(await wavFromRecording(new Blob(parts, {type: recorder.mimeType})));
          let bytes = "";
          for (const value of wav) bytes += String.fromCharCode(value);
          const output = await send("speech", {token: el("#token").value, wav: btoa(bytes)});
          if (!current(gen)) return;
          if (!output || !output.transcript) throw Error(output && output.error || "Command not recognized");
          el("#cmd").value = output.transcript;
          if (runContext && runContext.run_id) runContext = null;
          say("Review or correct the transcript, then select Confirm command & run. Nothing has run yet.");
        } catch (error) {
          if (current(gen)) say(error.message, true);
        }
      };
      rec.start();
      el("#mic").textContent = "Stop recording";
      say("Recording English command… select Stop recording. Microphone tracks are released when recording stops.");
    } catch (error) {
      if (recordingStream) recordingStream.getTracks().forEach(track => track.stop());
      recordingStream = null;
      if (current(gen)) say(error.message, true);
    }
  };

  el("#run").onclick = async () => {
    if (busy || !seed || !selected || identityBlocked) return;
    const job = selected, start = startFrame, selection = seed.slice(), command = el("#cmd").value;
    if (!selectedRouteMatches(job)) { say("The open CVAT task/job no longer matches the selection.", true); return; }
    if (!commandAction(command)) {
      say("Supported commands: “Track this part through the remaining frames”, “Follow this object to the end”, or “Track the selected part”.", true);
      return;
    }
    const gen = generation;
    busy = true;
    el("#run").disabled = true;
    el("#review").hidden = true;
    reviewed = [];
    let visible = 0;
    try {
      if (!runContext) {
        const output = await send("context", {token: el("#token").value, job_id: job.id,
                                              config_digest: jobsPayload.config_digest});
        if (!current(gen)) return;
        if (!output || output.error) throw Error(output && output.error || "Could not create the run context");
        runContext = output;
      }
      let runId = runContext.run_id;
      for (let index = start; index <= job.frame_end; index++) {
        const blob = await image(job, index, gen);
        const picture = await createImageBitmap(blob);
        try {
          const data = await blobBase64(blob);
          if (!current(gen)) return;
          const output = await send("inspect", {token: el("#token").value, job_id: job.id, index,
            frame: {context_id: runContext.context_id, config_digest: jobsPayload.config_digest,
                    source_digest: job.source_digest, selection, command, start_frame: start, image: data}});
          if (!current(gen)) return;
          if (!output || output.error) throw Error(output && output.error || "Worker unavailable");
          runId = output.run_id;
          runContext.run_id = runId;              // resume replays this run instead of creating another
          draw(picture, output.box);
          reviewed[index - start] = {blob, box: output.box, run_id: runId};
          if (output.box) visible++;
          say(`Frame ${index} · ${output.state} · Job ${job.job_id} · Read-only`);
        } finally {
          picture.close();
        }
      }
      const total = job.frame_end - start + 1;
      const slide = el("#slide");
      slide.min = 0;
      slide.max = total - 1;
      slide.value = total - 1;
      el("output").value = job.frame_end;
      el("#review").hidden = false;
      say(`${visible}/${total} proposals · Task ${job.task_id} · Job ${job.job_id} · Run ${String(runId).slice(0, 12)} · Read-only — nothing written to CVAT.`);
      slide.oninput = async () => {
        const offset = Number(slide.value), item = reviewed[offset];
        if (!item || busy || !current(gen)) return;
        const picture = await createImageBitmap(item.blob);
        if (Number(slide.value) === offset && current(gen)) {
          draw(picture, item.box);
          el("output").value = start + offset;
        }
        picture.close();
      };
    } catch (error) {
      if (current(gen)) say(error.message, true);
    } finally {
      if (current(gen)) {
        busy = false;
        el("#run").disabled = !seed;
      }
    }
  };

  const timer = setInterval(() => {
    const route = cvatJobRoute(location.href);
    if (!route) { close(); return; }
    if (route.path !== path) {
      path = route.path;
      invalidate();
      if (jobsPayload) chooseRouteJob();
      else say("CVAT route changed. Reconnect to validate this job.");
    }
  }, 200);
})();
