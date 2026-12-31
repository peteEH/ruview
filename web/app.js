(() => {
  "use strict";

  const COCO_EDGES = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  // DOM refs
  const sourceModeEl = document.getElementById("source-mode");
  const meshGroupEl = document.getElementById("mesh-group");
  const meshSelectEl = document.getElementById("mesh-select");
  const scenarioGroupEl = document.getElementById("scenario-group");
  const scenarioSelectEl = document.getElementById("scenario-select");
  const wallToggleEl = document.getElementById("wall-toggle");
  const calibrateBtn = document.getElementById("calibrate-btn");
  const recordBtn = document.getElementById("record-btn");
  const resetLayoutBtn = document.getElementById("reset-layout-btn");
  const themeBtn = document.getElementById("theme-btn");
  const themeLabelEl = document.getElementById("theme-label");
  const connStatusEl = document.getElementById("conn-status");

  const poseReadoutEl = document.getElementById("pose-readout");
  const poseConfEl = document.getElementById("pose-conf");
  const locCoordsEl = document.getElementById("loc-coords");
  const rxCountEl = document.getElementById("rx-count");
  const txChannelEl = document.getElementById("tx-channel");
  const rxSubcarriersEl = document.getElementById("rx-subcarriers");
  const alertBannerEl = document.getElementById("alert-banner");
  const presenceStateEl = document.getElementById("presence-state");
  const presenceScoreEl = document.getElementById("presence-score");
  const presenceMeterEl = document.getElementById("presence-meter");
  const presenceTrackEl = document.getElementById("presence-meter-track");
  const thresholdSliderEl = document.getElementById("threshold-slider");
  const thresholdDisplayEl = document.getElementById("threshold-display");
  const thresholdMarkerEl = document.getElementById("threshold-marker");
  const breathingBpmEl = document.getElementById("breathing-bpm");
  const breathingConfEl = document.getElementById("breathing-conf");
  const motionIndexEl = document.getElementById("motion-index");
  const rssiValEl = document.getElementById("rssi-val");
  const noiseValEl = document.getElementById("noise-val");
  const rateValEl = document.getElementById("rate-val");
  const nodesListEl = document.getElementById("nodes-list");
  const eventListEl = document.getElementById("event-list");
  const recordingsListEl = document.getElementById("recordings-list");
  const refreshRecordingsBtn = document.getElementById("refresh-recordings-btn");
  const stopReplayBtn = document.getElementById("stop-replay-btn");
  const replayMetaEl = document.getElementById("replay-meta");
  const recordingStatusEl = document.getElementById("recording-status");
  const heatmapToggleEl = document.getElementById("heatmap-toggle");
  const activeZoneEl = document.getElementById("active-zone");
  const labelSelectEl = document.getElementById("label-select");
  const durationSelectEl = document.getElementById("duration-select");
  const guidedBtn = document.getElementById("guided-btn");
  const trainRfBtn = document.getElementById("train-rf-btn");
  const guidedStatusEl = document.getElementById("guided-status");
  const modelBadgeEl = document.getElementById("model-badge");
  const rfProbsRowEl = document.getElementById("rf-probs-row");
  const historySamplesEl = document.getElementById("history-samples");
  const histOccEl = document.getElementById("hist-occ");
  const histBpmEl = document.getElementById("hist-bpm");
  const histPeakEl = document.getElementById("hist-peak");
  const histFallsEl = document.getElementById("hist-falls");
  const securityBadgeEl = document.getElementById("security-badge");
  const allowlistSummaryEl = document.getElementById("allowlist-summary");
  const webhookUrlEl = document.getElementById("webhook-url");
  const webhookSaveBtn = document.getElementById("webhook-save-btn");
  const webhookStatusEl = document.getElementById("webhook-status");
  const haExportBtn = document.getElementById("ha-export-btn");
  const poseToggleEl = document.getElementById("pose-toggle");
  const agcToggleEl = document.getElementById("agc-toggle");
  const maskToggleEl = document.getElementById("mask-toggle");
  const domHzReadoutEl = document.getElementById("dom-hz-readout");
  const diagHealthEl = document.getElementById("diag-health");
  const replayTransportEl = document.getElementById("replay-transport");
  const replayPauseBtn = document.getElementById("replay-pause-btn");
  const replaySpeedSelectEl = document.getElementById("replay-speed-select");
  const replayScrubberEl = document.getElementById("replay-scrubber");
  const replayFrameCounterEl = document.getElementById("replay-frame-counter");
  const serialPortSelectEl = document.getElementById("serial-port-select");
  const serialBaudSelectEl = document.getElementById("serial-baud-select");
  const serialRefreshBtn = document.getElementById("serial-refresh-btn");
  const serialConnectBtn = document.getElementById("serial-connect-btn");
  const serialStatusEl = document.getElementById("serial-status");
  const sessionNotesEl = document.getElementById("session-notes");
  const sequenceBtn = document.getElementById("sequence-btn");
  const confusionWrapEl = document.getElementById("confusion-wrap");
  const whFallEl = document.getElementById("wh-fall");
  const whPresenceEl = document.getElementById("wh-presence");
  const webhookTestBtn = document.getElementById("webhook-test-btn");
  const mqttHostEl = document.getElementById("mqtt-host");
  const mqttPrefixEl = document.getElementById("mqtt-prefix");
  const mqttSaveBtn = document.getElementById("mqtt-save-btn");
  const allowlistInputEl = document.getElementById("allowlist-input");
  const allowlistSaveBtn = document.getElementById("allowlist-save-btn");
  const txMacInputEl = document.getElementById("tx-mac-input");
  const txMacSaveBtn = document.getElementById("tx-mac-save-btn");
  const txMacSummaryEl = document.getElementById("tx-mac-summary");

  const canvases = {
    spatial: document.getElementById("spatial-canvas"),
    breath: document.getElementById("breath-canvas"),
    amp: document.getElementById("amp-canvas"),
    waterfall: document.getElementById("waterfall-canvas"),
    phase: document.getElementById("phase-canvas"),
    trends: document.getElementById("trends-canvas"),
    doppler: document.getElementById("doppler-canvas"),
  };

  // Rolling state buffers
  const trendHistory = [];
  const MAX_TRENDS = 90;
  const breathHistory = [];
  const MAX_BREATH = 160;
  const waterfallRows = [];
  const MAX_WATERFALL = 96;
  let lastData = null;
  let ws = null;
  let reconnectTimer = null;
  let currentLayout = {
    room_name: "Living Room Lab",
    wall_enabled: true,
    wall_x: 0.24,
    tx: { id: 0, label: "TX · ESP32-C3", x: 0.10, y: 0.50 },
    rx_nodes: [
      { id: 1, label: "RX1 · ESP32-S3", x: 0.88, y: 0.50 },
      { id: 2, label: "RX2 · ESP32-S3", x: 0.78, y: 0.18 },
      { id: 3, label: "RX3 · ESP32-C3", x: 0.78, y: 0.82 },
    ],
  };
  let simNodesCount = 3;
  let draggingNode = null; // { type: "tx" | "rx", index: number }

  // Theme handling
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("ruview-theme", theme);
    themeLabelEl.textContent = theme === "dark" ? "Light" : "Dark";
  }

  applyTheme(localStorage.getItem("ruview-theme") || "dark");

  themeBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
    if (lastData) drawAll(lastData);
  });

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width * dpr));
    const h = Math.max(10, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  async function postJson(url, body) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      return await res.json();
    } catch (err) {
      console.error("API request failed:", url, err);
      return null;
    }
  }

  function sendCommand(cmd, payload, fallbackUrl) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd, ...payload }));
      return;
    }
    if (fallbackUrl) postJson(fallbackUrl, payload);
  }

  function syncModeControls(mode) {
    scenarioGroupEl.style.display = mode === "sim" ? "flex" : "none";
    meshGroupEl.style.display = mode === "sim" ? "flex" : "none";
  }

  sourceModeEl.addEventListener("change", () => {
    const mode = sourceModeEl.value;
    syncModeControls(mode);
    sendCommand("mode", { mode }, "/api/mode");
  });

  meshSelectEl.addEventListener("change", () => {
    simNodesCount = Number(meshSelectEl.value);
    rxCountEl.textContent = String(simNodesCount);
    sendCommand("config", { sim_nodes: simNodesCount }, "/api/config");
  });

  scenarioSelectEl.addEventListener("change", () => {
    sendCommand(
      "scenario",
      { scenario: scenarioSelectEl.value, through_wall: wallToggleEl.checked },
      "/api/scenario"
    );
  });

  wallToggleEl.addEventListener("change", () => {
    currentLayout.wall_enabled = wallToggleEl.checked;
    sendCommand("config", { through_wall: wallToggleEl.checked }, "/api/config");
    if (lastData) drawSpatial(lastData);
  });

  calibrateBtn.addEventListener("click", () => {
    calibrateBtn.disabled = true;
    calibrateBtn.textContent = "Calibrating…";
    sendCommand("calibrate", {}, "/api/calibrate");
    setTimeout(() => {
      calibrateBtn.disabled = false;
      calibrateBtn.textContent = "Calibrate";
    }, 2600);
  });

  resetLayoutBtn.addEventListener("click", () => {
    currentLayout = {
      room_name: "Living Room Lab",
      wall_enabled: wallToggleEl.checked,
      wall_x: 0.24,
      tx: { id: 0, label: "TX · ESP32-C3", x: 0.10, y: 0.50 },
      rx_nodes: [
        { id: 1, label: "RX1 · ESP32-S3", x: 0.88, y: 0.50 },
        { id: 2, label: "RX2 · ESP32-S3", x: 0.78, y: 0.18 },
        { id: 3, label: "RX3 · ESP32-C3", x: 0.78, y: 0.82 },
      ],
    };
    sendCommand("layout", { layout: currentLayout }, "/api/layout");
    if (lastData) drawSpatial(lastData);
  });

  recordBtn.addEventListener("click", async () => {
    const isRecording = recordBtn.getAttribute("aria-pressed") === "true";
    if (!isRecording) {
      const res = await postJson("/api/recording/start");
      if (res && res.recording) {
        recordBtn.setAttribute("aria-pressed", "true");
        recordBtn.textContent = "Stop Rec";
        recordingStatusEl.textContent = `REC → recordings/${res.file}`;
      }
    } else {
      const res = await postJson("/api/recording/stop");
      recordBtn.setAttribute("aria-pressed", "false");
      recordBtn.textContent = "Record";
      if (res && res.saved) {
        recordingStatusEl.textContent = `Saved ${res.saved.frames} frames → ${res.saved.file}`;
        loadRecordings();
      }
    }
  });

  thresholdSliderEl.addEventListener("input", () => {
    const val = Number(thresholdSliderEl.value);
    thresholdDisplayEl.textContent = `${val}%`;
    thresholdMarkerEl.style.left = `${val}%`;
  });

  thresholdSliderEl.addEventListener("change", () => {
    sendCommand(
      "config",
      { presence_threshold: Number(thresholdSliderEl.value) / 100 },
      "/api/config"
    );
  });

  if (poseToggleEl) {
    poseToggleEl.addEventListener("change", () => {
      if (lastData) drawSpatial(lastData);
    });
  }

  if (agcToggleEl) {
    agcToggleEl.addEventListener("change", () => {
      sendCommand("config", { agc_enabled: agcToggleEl.checked }, "/api/config");
    });
  }

  if (maskToggleEl) {
    maskToggleEl.addEventListener("change", () => {
      sendCommand("config", { mask_null_subcarriers: maskToggleEl.checked }, "/api/config");
    });
  }

  if (heatmapToggleEl) {
    heatmapToggleEl.addEventListener("change", () => {
      if (lastData) drawSpatial(lastData);
    });
  }

  if (guidedBtn) {
    guidedBtn.addEventListener("click", () => {
      const label = labelSelectEl.value;
      const duration_s = Number(durationSelectEl.value);
      const notes = sessionNotesEl ? sessionNotesEl.value.trim() : "";
      guidedStatusEl.textContent = `Starting ${label} (${duration_s}s)…`;
      sendCommand("guided_start", { label, duration_s, notes }, "/api/training/guided/start");
    });
  }

  if (sequenceBtn) {
    sequenceBtn.addEventListener("click", () => {
      const duration_s = Number(durationSelectEl.value);
      const notes = sessionNotesEl ? sessionNotesEl.value.trim() : "";
      const labels = ["empty", "standing", "breathing", "walking", "lying"];
      guidedStatusEl.textContent = `Sequence wizard (${labels.length}×${duration_s}s)…`;
      sendCommand("guided_sequence", { labels, duration_s, notes }, "/api/training/guided/sequence");
    });
  }

  if (trainRfBtn) {
    trainRfBtn.addEventListener("click", () => {
      trainRfBtn.disabled = true;
      trainRfBtn.textContent = "Training…";
      sendCommand("train_rf", { bootstrap: true }, "/api/training/train");
      setTimeout(() => {
        trainRfBtn.disabled = false;
        trainRfBtn.textContent = "Train RF Model";
        loadRecordings();
      }, 900);
    });
  }

  // Replay transport controls
  let replayPaused = false;
  if (replayPauseBtn) {
    replayPauseBtn.addEventListener("click", () => {
      replayPaused = !replayPaused;
      replayPauseBtn.textContent = replayPaused ? "Resume" : "Pause";
      sendCommand("replay_control", { paused: replayPaused }, "/api/replay/control");
    });
  }
  if (replaySpeedSelectEl) {
    replaySpeedSelectEl.addEventListener("change", () => {
      sendCommand(
        "replay_control",
        { speed: Number(replaySpeedSelectEl.value) },
        "/api/replay/control"
      );
    });
  }
  if (replayScrubberEl) {
    replayScrubberEl.addEventListener("change", () => {
      sendCommand(
        "replay_control",
        { seek_index: Number(replayScrubberEl.value) },
        "/api/replay/control"
      );
    });
  }

  // USB Serial controls
  async function scanSerialPorts() {
    if (!serialPortSelectEl) return;
    try {
      const res = await fetch("/api/serial/ports");
      const data = await res.json();
      const ports = data.ports || [];
      if (ports.length === 0) {
        serialPortSelectEl.innerHTML = '<option value="">No USB serial ports detected</option>';
      } else {
        serialPortSelectEl.innerHTML = ports
          .map((p) => `<option value="${p.device}">${p.device} — ${p.description}</option>`)
          .join("");
      }
      if (serialStatusEl && data.status) {
        serialStatusEl.textContent = data.status.available
          ? data.status.running
            ? `Connected (${data.status.frames_read} frames)`
            : "Ready"
          : "pyserial missing";
      }
    } catch {
      if (serialStatusEl) serialStatusEl.textContent = "scan failed";
    }
  }
  if (serialRefreshBtn) serialRefreshBtn.addEventListener("click", scanSerialPorts);
  if (serialConnectBtn) {
    serialConnectBtn.addEventListener("click", async () => {
      const isConnected = serialConnectBtn.textContent === "Disconnect";
      if (isConnected) {
        await postJson("/api/serial/disconnect");
        serialConnectBtn.textContent = "Connect";
        if (serialStatusEl) serialStatusEl.textContent = "Disconnected";
        return;
      }
      const port = serialPortSelectEl.value;
      if (!port) {
        if (serialStatusEl) serialStatusEl.textContent = "Pick a port first";
        return;
      }
      const res = await postJson("/api/serial/connect", {
        port,
        baudrate: Number(serialBaudSelectEl.value),
        node_id: 1,
      });
      if (res && res.ok) {
        serialConnectBtn.textContent = "Disconnect";
        sourceModeEl.value = "serial";
        syncModeControls("serial");
        if (serialStatusEl) serialStatusEl.textContent = `Connected ${port}`;
      } else if (serialStatusEl) {
        serialStatusEl.textContent = (res && res.detail) || "Connect failed";
      }
    });
  }

  if (webhookSaveBtn && webhookUrlEl) {
    webhookSaveBtn.addEventListener("click", async () => {
      const url = webhookUrlEl.value.trim();
      const events = [];
      if (whFallEl && whFallEl.checked) events.push("fall");
      if (whPresenceEl && whPresenceEl.checked) events.push("presence");
      const res = await postJson("/api/integrations/config", {
        webhook_url: url,
        webhook_enabled: Boolean(url),
        webhook_events: events,
      });
      if (res && webhookStatusEl) {
        webhookStatusEl.textContent = url ? "Webhook saved (enabled)" : "Webhook disabled";
      }
    });
  }

  if (webhookTestBtn) {
    webhookTestBtn.addEventListener("click", async () => {
      const res = await postJson("/api/integrations/test", {});
      if (webhookStatusEl) {
        webhookStatusEl.textContent = res && res.dispatched ? "Test webhook sent" : "Set webhook URL first";
      }
    });
  }

  if (mqttSaveBtn && mqttHostEl) {
    mqttSaveBtn.addEventListener("click", async () => {
      const host = mqttHostEl.value.trim();
      const prefix = mqttPrefixEl ? mqttPrefixEl.value.trim() : "ruview/living_room";
      const res = await postJson("/api/integrations/config", {
        mqtt_host: host,
        mqtt_topic_prefix: prefix,
        mqtt_enabled: Boolean(host),
      });
      if (res && webhookStatusEl) {
        if (!res.mqtt_library_installed) {
          webhookStatusEl.textContent = "MQTT saved (install paho-mqtt to connect)";
        } else if (res.mqtt_connected) {
          webhookStatusEl.textContent = `MQTT connected (${host})`;
        } else {
          webhookStatusEl.textContent = res.mqtt_last_error || "MQTT connecting…";
        }
      }
    });
  }

  if (allowlistSaveBtn && allowlistInputEl) {
    allowlistSaveBtn.addEventListener("click", async () => {
      const cidrs = allowlistInputEl.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      sendCommand("allowlist", { cidrs }, "/api/security/allowlist");
      if (allowlistSummaryEl) allowlistSummaryEl.textContent = `CIDRs: ${cidrs.join(", ")}`;
    });
  }

  if (txMacSaveBtn && txMacInputEl) {
    txMacSaveBtn.addEventListener("click", () => {
      const macs = txMacInputEl.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      sendCommand("tx_macs", { macs }, "/api/security/tx-macs");
      if (txMacSummaryEl) {
        txMacSummaryEl.textContent = macs.length ? `TX MAC: ${macs.join(", ")}` : "TX MAC: all";
      }
    });
  }

  if (haExportBtn) {
    haExportBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/integrations/homeassistant");
        const json = await res.json();
        const blob = new Blob([JSON.stringify(json, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "ruview_homeassistant_mqtt.json";
        a.click();
        URL.revokeObjectURL(a.href);
        if (webhookStatusEl) webhookStatusEl.textContent = "Exported HA MQTT discovery JSON";
      } catch (err) {
        console.error("Failed to export HA discovery:", err);
      }
    });
  }

  // Recordings & Replay
  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function loadRecordings() {
    try {
      const res = await fetch("/api/recordings");
      const data = await res.json();
      const recs = data.recordings || [];
      if (recs.length === 0) {
        recordingsListEl.innerHTML =
          '<p class="event-empty">No saved recordings yet. Click <strong>Record</strong> above to capture CSI frames.</p>';
        return;
      }
      recordingsListEl.innerHTML = recs
        .map(
          (r) => `
          <div class="rec-row">
            <div class="rec-info">
              <span class="rec-name mono">${r.name}</span>
              <span class="rec-size mono">${formatBytes(r.size_bytes)}</span>
            </div>
            <div class="rec-actions">
              <button type="button" class="btn btn-secondary btn-sm" data-replay="${r.name}">Replay</button>
              <a class="btn btn-ghost btn-sm" href="/api/recordings/${encodeURIComponent(r.name)}" download>Export</a>
              <button type="button" class="btn btn-ghost btn-sm" data-delete="${r.name}">Delete</button>
            </div>
          </div>`
        )
        .join("");

      recordingsListEl.querySelectorAll("[data-replay]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const file = btn.getAttribute("data-replay");
          sendCommand("replay_start", { file, speed: 1.0, loop: true }, "/api/replay/start");
          sourceModeEl.value = "replay";
          syncModeControls("replay");
        });
      });
      recordingsListEl.querySelectorAll("[data-delete]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const file = btn.getAttribute("data-delete");
          await fetch(`/api/recordings/${encodeURIComponent(file)}`, { method: "DELETE" });
          loadRecordings();
        });
      });
    } catch (err) {
      console.error("Failed to load recordings:", err);
    }
  }

  refreshRecordingsBtn.addEventListener("click", loadRecordings);
  stopReplayBtn.addEventListener("click", () => {
    sendCommand("replay_stop", {}, "/api/replay/stop");
    sourceModeEl.value = "sim";
    syncModeControls("sim");
  });

  // Draggable TX/RX nodes on Spatial Canvas
  function getCanvasNormPos(evt) {
    const rect = canvases.spatial.getBoundingClientRect();
    const x = Math.max(0.05, Math.min(0.95, (evt.clientX - rect.left) / rect.width));
    const y = Math.max(0.08, Math.min(0.92, (evt.clientY - rect.top) / rect.height));
    return { x, y, w: rect.width, h: rect.height };
  }

  canvases.spatial.addEventListener("pointerdown", (evt) => {
    const { x, y, w, h } = getCanvasNormPos(evt);
    const hitR = 24;
    const tx = currentLayout.tx;
    if (Math.hypot((tx.x - x) * w, (tx.y - y) * h) <= hitR) {
      draggingNode = { type: "tx", index: -1 };
      canvases.spatial.classList.add("dragging");
      canvases.spatial.setPointerCapture(evt.pointerId);
      return;
    }
    const activeCount = sourceModeEl.value === "sim" ? simNodesCount : currentLayout.rx_nodes.length;
    for (let i = 0; i < Math.min(activeCount, currentLayout.rx_nodes.length); i++) {
      const n = currentLayout.rx_nodes[i];
      if (Math.hypot((n.x - x) * w, (n.y - y) * h) <= hitR) {
        draggingNode = { type: "rx", index: i };
        canvases.spatial.classList.add("dragging");
        canvases.spatial.setPointerCapture(evt.pointerId);
        return;
      }
    }
  });

  canvases.spatial.addEventListener("pointermove", (evt) => {
    if (!draggingNode) return;
    const { x, y } = getCanvasNormPos(evt);
    if (draggingNode.type === "tx") {
      currentLayout.tx.x = Number(x.toFixed(3));
      currentLayout.tx.y = Number(y.toFixed(3));
    } else {
      currentLayout.rx_nodes[draggingNode.index].x = Number(x.toFixed(3));
      currentLayout.rx_nodes[draggingNode.index].y = Number(y.toFixed(3));
    }
    if (lastData) drawSpatial(lastData);
  });

  function finishDrag() {
    if (!draggingNode) return;
    draggingNode = null;
    canvases.spatial.classList.remove("dragging");
    sendCommand("layout", { layout: currentLayout }, "/api/layout");
  }

  canvases.spatial.addEventListener("pointerup", finishDrag);
  canvases.spatial.addEventListener("pointercancel", finishDrag);

  // Drawing functions
  function drawSpatial(d) {
    const { ctx, w, h } = resizeCanvas(canvases.spatial);
    const bg = cssVar("--canvas-bg");
    const gridColor = cssVar("--canvas-grid");
    const accent = cssVar("--accent");
    const ok = cssVar("--signal-ok");
    const warn = cssVar("--signal-warn");
    const alert = cssVar("--signal-alert");
    const muted = cssVar("--muted");
    const text = cssVar("--text");

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle measurement grid
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    const step = 40;
    for (let x = step; x < w; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // 2D RF Fresnel zone-occupancy heatmap overlay
    if (heatmapToggleEl && heatmapToggleEl.checked && Array.isArray(d.heatmap) && d.heatmap.length > 0) {
      const rows = d.heatmap.length;
      const cols = d.heatmap[0].length || 1;
      const cellW = w / cols;
      const cellH = h / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = Math.max(0, Math.min(1, Number(d.heatmap[r][c] || 0)));
          if (val < 0.08) continue;
          const alpha = 0.05 + val * 0.28;
          if (val > 0.62) {
            ctx.fillStyle = `rgba(251, 191, 36, ${alpha.toFixed(3)})`;
          } else if (val > 0.32) {
            ctx.fillStyle = `rgba(52, 211, 153, ${alpha.toFixed(3)})`;
          } else {
            ctx.fillStyle = `rgba(56, 217, 245, ${alpha.toFixed(3)})`;
          }
          ctx.fillRect(c * cellW + 1, r * cellH + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2));
        }
      }
    }

    const tx = currentLayout.tx;
    const txX = tx.x * w;
    const txY = tx.y * h;
    const activeRx =
      d.mode === "sim"
        ? currentLayout.rx_nodes.slice(0, d.sim_nodes || simNodesCount)
        : currentLayout.rx_nodes;
    const energies = d.link_energies || {};

    // Draw RF link beams between TX and each RX node
    for (const rn of activeRx) {
      const rxX = rn.x * w;
      const rxY = rn.y * h;
      const e = Math.max(0, Math.min(1, Number(energies[rn.id] || 0)));

      // Link line weighted by disturbance energy
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(txX, txY);
      ctx.lineTo(rxX, rxY);
      ctx.strokeStyle = e > 0.55 ? warn : e > 0.25 ? ok : accent;
      ctx.globalAlpha = 0.18 + e * 0.42;
      ctx.lineWidth = 1.2 + e * 2.8;
      ctx.stroke();
      ctx.restore();

      // Subtle Fresnel ellipse on primary link or disturbed link
      if (e > 0.15 || rn.id === 1) {
        const dx = rxX - txX;
        const dy = rxY - txY;
        const dist = Math.hypot(dx, dy);
        const angle = Math.atan2(dy, dx);
        ctx.save();
        ctx.translate((txX + rxX) / 2, (txY + rxY) / 2);
        ctx.rotate(angle);
        ctx.beginPath();
        ctx.ellipse(0, 0, dist * 0.5, Math.max(22, dist * 0.16), 0, 0, Math.PI * 2);
        ctx.strokeStyle = d.present ? ok : accent;
        ctx.globalAlpha = 0.08 + e * 0.14;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      }
    }

    // Disturbance field glow around subject
    if (d.present && d.keypoints && d.keypoints.length > 0) {
      const hip = d.keypoints[11] || d.keypoints[0];
      const hx = hip.x * w;
      const hy = hip.y * h;
      const energy = Math.min(1, d.presence_score * 0.7 + d.motion_index * 0.6);
      const radius = Math.min(w, h) * (0.20 + energy * 0.18);
      const grad = ctx.createRadialGradient(hx, hy, 8, hx, hy, radius);
      const isAlert = d.pose === "lying";
      grad.addColorStop(
        0,
        isAlert
          ? "rgba(251, 113, 133, 0.26)"
          : d.motion_index > 0.45
          ? "rgba(251, 191, 36, 0.24)"
          : "rgba(52, 211, 153, 0.20)"
      );
      grad.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(hx, hy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    // Dashed wall line if enabled
    if (wallToggleEl.checked) {
      const wallX = (currentLayout.wall_x || 0.24) * w;
      ctx.save();
      ctx.setLineDash([7, 6]);
      ctx.strokeStyle = warn;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(wallX, 18);
      ctx.lineTo(wallX, h - 18);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = warn;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillText("WALL", wallX + 7, 28);
    }

    // Draw TX & RX nodes
    drawNode(ctx, txX, txY, "TX", "ESP32-C3", accent, text, muted);
    for (const rn of activeRx) {
      drawNode(ctx, rn.x * w, rn.y * h, `R${rn.id}`, rn.label.replace(/^RX\d\s*·\s*/, ""), ok, text, muted);
    }

    // Draw multi-target RF hotspot track badges (T1, T2, ...)
    if (Array.isArray(d.targets) && d.targets.length > 0) {
      for (const tgt of d.targets) {
        const tx_ = tgt.x * w;
        const ty_ = tgt.y * h;
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(tx_, ty_, 18, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = accent;
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText(tgt.id, tx_ + 14, ty_ - 14);
      }
    }

    // Draw COCO-17 skeleton only when Pose overlay is enabled
    const showPose = !poseToggleEl || poseToggleEl.checked;
    if (showPose && d.present && d.keypoints && d.keypoints.length === 17) {
      const boneColor = d.pose === "lying" ? alert : d.motion_index > 0.45 ? warn : ok;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      ctx.strokeStyle = boneColor;
      ctx.lineWidth = 3.2;
      for (const [a, b] of COCO_EDGES) {
        const ka = d.keypoints[a];
        const kb = d.keypoints[b];
        if (!ka || !kb) continue;
        ctx.beginPath();
        ctx.moveTo(ka.x * w, ka.y * h);
        ctx.lineTo(kb.x * w, kb.y * h);
        ctx.stroke();
      }

      const nose = d.keypoints[0];
      const lShoulder = d.keypoints[5];
      const rShoulder = d.keypoints[6];
      const lEar = d.keypoints[3];
      const rEar = d.keypoints[4];
      const headR = Math.max(10, Math.hypot((rEar.x - lEar.x) * w, (rEar.y - lEar.y) * h) * 0.65);
      // Connect shoulder midpoint to head center (neck)
      const neckX = ((lShoulder.x + rShoulder.x) / 2) * w;
      const neckY = ((lShoulder.y + rShoulder.y) / 2) * h;
      ctx.beginPath();
      ctx.moveTo(neckX, neckY);
      ctx.lineTo(nose.x * w, nose.y * h - 2);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(nose.x * w, nose.y * h - 2, headR, 0, Math.PI * 2);
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.strokeStyle = boneColor;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      for (let i = 5; i < 17; i++) {
        const k = d.keypoints[i];
        ctx.beginPath();
        ctx.arc(k.x * w, k.y * h, 4.1, 0, Math.PI * 2);
        ctx.fillStyle = text;
        ctx.fill();
        ctx.strokeStyle = boneColor;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    } else {
      ctx.fillStyle = muted;
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("NO HUMAN SIGNATURE DETECTED", w * 0.54, h * 0.5);
      ctx.textAlign = "start";
    }
  }

  function drawNode(ctx, x, y, badge, sublabel, color, textColor, mutedColor) {
    ctx.beginPath();
    ctx.arc(x, y, 15, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(19, 25, 33, 0.78)";
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = textColor;
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(badge, x, y + 0.5);

    ctx.fillStyle = mutedColor;
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillText(sublabel, x, y + 26);
    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  }

  function drawBreath() {
    const { ctx, w, h } = resizeCanvas(canvases.breath);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = cssVar("--canvas-grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (breathHistory.length < 2) return;
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 2;
    ctx.beginPath();
    const stepX = w / (MAX_BREATH - 1);
    const offset = MAX_BREATH - breathHistory.length;
    for (let i = 0; i < breathHistory.length; i++) {
      const x = (offset + i) * stepX;
      const y = h / 2 - Math.max(-1.4, Math.min(1.4, breathHistory[i])) * (h * 0.32);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function drawAmplitude(d) {
    const { ctx, w, h } = resizeCanvas(canvases.amp);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    const amps = d.amplitude || [];
    const base = d.baseline || [];
    if (amps.length === 0) return;

    const maxVal = Math.max(40, ...amps, ...base) * 1.1;
    const pad = 10;
    const usableH = h - pad * 2;
    const stepX = w / Math.max(1, amps.length - 1);

    if (base.length === amps.length) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = cssVar("--muted");
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      base.forEach((v, i) => {
        const x = i * stepX;
        const y = h - pad - (v / maxVal) * usableH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 2;
    ctx.beginPath();
    amps.forEach((v, i) => {
      const x = i * stepX;
      const y = h - pad - (v / maxVal) * usableH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function drawWaterfall() {
    const { ctx, w, h } = resizeCanvas(canvases.waterfall);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    if (waterfallRows.length === 0) return;
    const nRows = waterfallRows.length;
    const nCols = waterfallRows[0].length;
    const cellW = w / Math.max(1, nCols);
    const cellH = h / MAX_WATERFALL;

    for (let r = 0; r < nRows; r++) {
      const row = waterfallRows[r];
      const y = h - (nRows - r) * cellH;
      for (let c = 0; c < row.length; c++) {
        const mag = Math.min(1, Math.abs(row[c]) / 12.0);
        let red, green, blue;
        if (mag < 0.5) {
          const t = mag * 2;
          red = Math.round(14 + t * 28);
          green = Math.round(28 + t * 175);
          blue = Math.round(48 + t * 140);
        } else {
          const t = (mag - 0.5) * 2;
          red = Math.round(42 + t * 210);
          green = Math.round(203 - t * 20);
          blue = Math.round(188 - t * 150);
        }
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
        ctx.fillRect(c * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }

  function drawPhase(d) {
    const { ctx, w, h } = resizeCanvas(canvases.phase);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = cssVar("--canvas-grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const phase = d.phase || [];
    if (phase.length < 2) return;
    const maxAbs = Math.max(1.2, ...phase.map((v) => Math.abs(v)));
    const stepX = w / (phase.length - 1);

    ctx.strokeStyle = cssVar("--signal-ok");
    ctx.lineWidth = 2;
    ctx.beginPath();
    phase.forEach((v, i) => {
      const x = i * stepX;
      const y = h / 2 - (v / maxAbs) * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function drawTrends() {
    if (!canvases.trends) return;
    const { ctx, w, h } = resizeCanvas(canvases.trends);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = cssVar("--canvas-grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    if (trendHistory.length < 2) return;
    const stepX = w / Math.max(1, MAX_TRENDS - 1);
    const offset = MAX_TRENDS - trendHistory.length;

    // Presence score trace
    ctx.strokeStyle = cssVar("--signal-ok");
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    trendHistory.forEach((pt, i) => {
      const x = (offset + i) * stepX;
      const y = h - 6 - Math.max(0, Math.min(1, pt.presence)) * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Motion index trace
    ctx.strokeStyle = cssVar("--signal-warn");
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    trendHistory.forEach((pt, i) => {
      const x = (offset + i) * stepX;
      const y = h - 6 - Math.max(0, Math.min(1, pt.motion)) * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function drawDoppler(d) {
    if (!canvases.doppler) return;
    const { ctx, w, h } = resizeCanvas(canvases.doppler);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    const bins = d.doppler_spectrum || [];
    if (bins.length === 0) return;
    const gap = 3;
    const barW = Math.max(4, (w - gap * (bins.length + 1)) / bins.length);
    const accent = cssVar("--accent");
    const warn = cssVar("--signal-warn");
    const ok = cssVar("--signal-ok");

    bins.forEach((v, i) => {
      const mag = Math.max(0.02, Math.min(1, Number(v || 0)));
      const bh = mag * (h - 16);
      const x = gap + i * (barW + gap);
      const y = h - 4 - bh;
      // Color by physical frequency band: breathing (low), gesture (mid), walking (high)
      ctx.fillStyle = i < 3 ? ok : i < 7 ? accent : warn;
      ctx.fillRect(x, y, barW, bh);
    });
  }

  function drawAll(d) {
    drawSpatial(d);
    drawBreath();
    drawAmplitude(d);
    drawWaterfall();
    drawPhase(d);
    drawTrends();
    drawDoppler(d);
  }

  function updateDom(d) {
    if (!draggingNode && d.layout && d.layout.rx_nodes) {
      currentLayout = d.layout;
    }

    const pct = Math.round((d.presence_score || 0) * 100);
    presenceScoreEl.textContent = `${pct}%`;
    presenceMeterEl.style.width = `${pct}%`;
    presenceMeterEl.classList.toggle("present", Boolean(d.present));
    presenceTrackEl.setAttribute("aria-valuenow", String(pct));

    presenceStateEl.textContent = d.calibrating
      ? `CAL ${Math.round((d.cal_progress || 0) * 100)}%`
      : d.present
      ? "OCCUPIED"
      : "EMPTY";
    presenceStateEl.classList.toggle("present", Boolean(d.present) && !d.calibrating);

    poseReadoutEl.textContent = (d.pose || "empty").toUpperCase();
    poseConfEl.textContent = d.pose_conf ? `${Math.round(d.pose_conf * 100)}%` : "—";
    txChannelEl.textContent = String(d.channel ?? 6);
    rxSubcarriersEl.textContent = String(d.subcarriers ?? 0);
    rxCountEl.textContent = String((d.nodes && d.nodes.length) || d.sim_nodes || 1);

    if (d.fused_pos) {
      locCoordsEl.textContent = `(${d.fused_pos.x.toFixed(2)}, ${d.fused_pos.y.toFixed(2)})`;
    } else {
      locCoordsEl.textContent = "single-link";
    }
    if (activeZoneEl) {
      activeZoneEl.textContent = d.active_zone || "—";
    }

    // Guided RF capture countdown (single or multi-step wizard)
    if (guidedStatusEl) {
      if (d.guided && d.guided.active) {
        const q = d.guided.queue_remaining ? ` (+${d.guided.queue_remaining} queued)` : "";
        guidedStatusEl.textContent = `LABELING "${d.guided.label}" · ${d.guided.remaining_s.toFixed(1)}s${q}`;
      } else if (guidedStatusEl.textContent.startsWith("LABELING")) {
        guidedStatusEl.textContent = "Capture saved";
        loadRecordings();
      }
    }

    // Pure-RF model status, holdout validation accuracy, confusion matrix & class probabilities
    if (modelBadgeEl && d.rf_model) {
      if (d.rf_model.trained) {
        const valAcc = Math.round((d.rf_model.val_accuracy ?? d.rf_model.train_accuracy ?? 0) * 100);
        const trAcc = Math.round((d.rf_model.train_accuracy || 0) * 100);
        modelBadgeEl.textContent = `TRAINED · VAL ${valAcc}% / TR ${trAcc}% (${d.rf_model.total_samples})`;
        modelBadgeEl.classList.add("present");
      } else {
        modelBadgeEl.textContent = "UNTRAINED";
        modelBadgeEl.classList.remove("present");
      }
      if (confusionWrapEl && d.rf_model.trained && d.rf_model.eval_labels && d.rf_model.eval_labels.length > 0) {
        const labels = d.rf_model.eval_labels;
        const cm = d.rf_model.confusion_matrix || {};
        const header = `<tr><th>True \\ Pred</th>${labels.map((l) => `<th>${l.slice(0, 4)}</th>`).join("")}</tr>`;
        const rowsHtml = labels
          .map((t) => {
            const cells = labels
              .map((p) => {
                const cnt = (cm[t] && cm[t][p]) || 0;
                const cls = t === p && cnt > 0 ? "cm-diag" : cnt > 0 ? "cm-err" : "";
                return `<td class="${cls}">${cnt}</td>`;
              })
              .join("");
            return `<tr><th>${t}</th>${cells}</tr>`;
          })
          .join("");
        confusionWrapEl.innerHTML = `<table class="cm-table">${header}${rowsHtml}</table>`;
        confusionWrapEl.classList.remove("hidden");
      }
    }
    if (rfProbsRowEl && d.rf_probs && Object.keys(d.rf_probs).length > 0) {
      const top = Object.entries(d.rf_probs).slice(0, 5);
      rfProbsRowEl.innerHTML = top
        .map(([lbl, p]) => {
          const pctVal = Math.round(p * 100);
          return `
            <div class="prob-chip">
              <span class="prob-label">${lbl}</span>
              <span class="prob-bar-wrap"><span class="prob-bar" style="width:${pctVal}%"></span></span>
              <span class="prob-val mono">${pctVal}%</span>
            </div>`;
        })
        .join("");
    }

    // Fall / lying alert banner
    if (d.alert && d.alert.message) {
      alertBannerEl.textContent = `ALERT: ${d.alert.message}`;
      alertBannerEl.classList.remove("hidden");
    } else {
      alertBannerEl.classList.add("hidden");
    }

    breathingBpmEl.textContent = d.breathing_bpm != null ? d.breathing_bpm.toFixed(1) : "—";
    breathingConfEl.textContent =
      d.breathing_conf > 0 ? `conf ${Math.round(d.breathing_conf * 100)}%` : "conf —";

    motionIndexEl.textContent = (d.motion_index || 0).toFixed(2);
    rssiValEl.textContent = `${d.rssi ?? "—"} dBm`;
    noiseValEl.textContent = `${d.noise_floor ?? "—"} dBm`;

    if (domHzReadoutEl) {
      domHzReadoutEl.textContent = `dom ${(d.dominant_hz || 0).toFixed(2)} Hz`;
    }
    if (diagHealthEl && d.diagnostics) {
      const dg = d.diagnostics;
      diagHealthEl.textContent = `Gaps ${dg.seq_gaps} · Jitter ${dg.max_jitter_ms}ms · AGC jumps ${dg.agc_jumps} · SC ${d.active_subcarriers ?? d.subcarriers}/${d.subcarriers}`;
    }

    if (d.nodes && d.nodes.length > 0) {
      const aggRate = d.nodes.reduce((sum, n) => sum + (n.online ? n.rate_hz : 0), 0);
      rateValEl.textContent = `${aggRate.toFixed(1)} Hz`;
      nodesListEl.innerHTML = d.nodes
        .map(
          (n) => `
          <div class="node-row">
            <span><strong>RX${n.node_id}</strong> · ch ${n.channel}</span>
            <span class="mono">${n.online ? "ONLINE" : "STALE"} · E ${(n.link_energy || 0).toFixed(2)} · loss ${(n.loss_pct || 0).toFixed(0)}%</span>
          </div>`
        )
        .join("");
    }

    if (d.events && d.events.length > 0) {
      eventListEl.innerHTML = d.events
        .map(
          (ev) => `
          <li class="event-item ${ev.severity || "info"}">
            <span class="event-time mono">${ev.time_str}</span>
            <span>${ev.message}</span>
          </li>`
        )
        .join("");
    }

    if (d.replay && d.replay.active) {
      stopReplayBtn.classList.remove("hidden");
      if (replayTransportEl) replayTransportEl.classList.remove("hidden");
      if (replayScrubberEl && d.replay.total > 0) {
        replayScrubberEl.max = String(d.replay.total - 1);
        replayScrubberEl.value = String(d.replay.index);
      }
      if (replayFrameCounterEl) {
        replayFrameCounterEl.textContent = `${d.replay.index}/${d.replay.total}`;
      }
      replayMetaEl.textContent = `Replaying ${d.replay.file} (${d.replay.index}/${d.replay.total})`;
    } else {
      stopReplayBtn.classList.add("hidden");
      if (replayTransportEl) replayTransportEl.classList.add("hidden");
      replayMetaEl.textContent = "Record raw JSONL CSI sessions or stream from USB-tethered ESP32";
    }

    if (d.history_summary) {
      const hs = d.history_summary;
      if (historySamplesEl) historySamplesEl.textContent = `${hs.samples} samples`;
      if (histOccEl) histOccEl.textContent = `${hs.occupancy_pct.toFixed(0)}%`;
      if (histBpmEl) histBpmEl.textContent = hs.avg_bpm != null ? hs.avg_bpm.toFixed(1) : "—";
      if (histPeakEl) histPeakEl.textContent = hs.peak_motion.toFixed(2);
      if (histFallsEl) histFallsEl.textContent = String(hs.fall_alerts);
    }

    if (d.security) {
      if (securityBadgeEl) {
        securityBadgeEl.textContent = `UDP OK ${d.security.accepted} · DROP ${d.security.dropped}`;
        securityBadgeEl.classList.add("present");
      }
      if (allowlistSummaryEl && Array.isArray(d.security.cidrs)) {
        allowlistSummaryEl.textContent = `CIDRs: ${d.security.cidrs.join(", ")}`;
      }
    }

    if (d.tx_mac_filter && txMacSummaryEl) {
      const tf = d.tx_mac_filter;
      const pinned = tf.allowed_macs && tf.allowed_macs.length > 0 ? tf.allowed_macs.join(", ") : "all";
      const seenCount = Array.isArray(tf.seen_macs) ? tf.seen_macs.length : 0;
      txMacSummaryEl.textContent = `TX MAC: ${pinned} · drop ${tf.dropped} (${seenCount} seen)`;
    }

    if (d.integrations && webhookStatusEl) {
      const mqttText = d.integrations.mqtt_connected
        ? `MQTT on (${d.integrations.mqtt_published})`
        : d.integrations.config && d.integrations.config.mqtt_enabled
        ? d.integrations.mqtt_last_error || "MQTT off"
        : "MQTT off";
      webhookStatusEl.textContent = `Webhook ${d.integrations.last_status} · ${mqttText}`;
    }

    if (d.recording) {
      recordingStatusEl.textContent = `REC · ${d.recording_frames} frames`;
    }
  }

  function handleTelemetry(d) {
    lastData = d;
    breathHistory.push(d.breathing_wave || 0);
    if (breathHistory.length > MAX_BREATH) breathHistory.shift();

    trendHistory.push({
      presence: Number(d.presence_score || 0),
      motion: Number(d.motion_index || 0),
    });
    if (trendHistory.length > MAX_TRENDS) trendHistory.shift();

    if (d.residual && d.residual.length > 0) {
      waterfallRows.push(d.residual);
      if (waterfallRows.length > MAX_WATERFALL) waterfallRows.shift();
    }

    updateDom(d);
    drawAll(d);
  }

  function connectWebSocket() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);

    ws.addEventListener("open", () => {
      connStatusEl.textContent = "LIVE";
      connStatusEl.className = "conn-indicator online";
    });

    ws.addEventListener("message", (event) => {
      try {
        handleTelemetry(JSON.parse(event.data));
      } catch (err) {
        console.error("Bad telemetry frame:", err);
      }
    });

    ws.addEventListener("close", () => {
      connStatusEl.textContent = "RECONNECTING";
      connStatusEl.className = "conn-indicator offline";
      reconnectTimer = setTimeout(connectWebSocket, 1500);
    });

    ws.addEventListener("error", () => {
      ws.close();
    });
  }

  window.addEventListener("resize", () => {
    if (lastData) drawAll(lastData);
  });

  fetch("/api/status")
    .then((r) => r.json())
    .then((st) => {
      if (st.mode) {
        sourceModeEl.value = st.mode;
        syncModeControls(st.mode);
      }
      if (st.sim_nodes) {
        simNodesCount = st.sim_nodes;
        meshSelectEl.value = String(st.sim_nodes);
      }
      if (st.layout) currentLayout = st.layout;
      if (st.scenario) scenarioSelectEl.value = st.scenario;
      if (typeof st.through_wall === "boolean") wallToggleEl.checked = st.through_wall;
      if (typeof st.presence_threshold === "number") {
        const val = Math.round(st.presence_threshold * 100);
        thresholdSliderEl.value = String(val);
        thresholdDisplayEl.textContent = `${val}%`;
        thresholdMarkerEl.style.left = `${val}%`;
      }
    })
    .catch(() => {})
    .finally(() => {
      loadRecordings();
      scanSerialPorts();
      connectWebSocket();
    });
})();
