(() => {
  "use strict";

  const CONFIG = {
    WS_URL: "ws://localhost:8000/ws/stream",
    TARGET_FPS: 15,
    CAPTURE_WIDTH: 480,
    JPEG_QUALITY: 0.92,
    INTERSECTION_START: 0.65,
    INTERSECTION_STOP: 0.30,
    RECONNECT_DELAY_MS: 2000,
    MAX_ACTIVE_SESSIONS: 4,
    MAX_POST_MAPPINGS: 30,
    MAX_WS_BUFFERED_BYTES: 512 * 1024,
  };

  const elementSessions = new WeakMap();
  const postMappings = new Map();
  const visibleRatios = new Map();
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: false });

  let ws = null;
  let reconnectTimer = null;
  let activeVideoEl = null;
  let captureTimer = null;
  let vfcHandle = null;
  let scanTimer = null;

  function injectStyles() {
    if (document.getElementById("deepguard-styles")) return;
    const style = document.createElement("style");
    style.id = "deepguard-styles";
    style.textContent = `
      .deepguard-pill-badge {
        position: absolute;
        top: 10px;
        left: 10px;
        z-index: 99999;
        padding: 5px 10px;
        border-radius: 9999px;
        background: rgba(11, 15, 23, 0.78);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.16);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        color: #f8fafc;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 11px;
        font-weight: 600;
        line-height: 1.2;
        pointer-events: none;
        transition: background 0.2s ease, border-color 0.2s ease;
        white-space: nowrap;
      }
      .deepguard-pill-badge.dg-real { border-color: rgba(20, 184, 166, 0.75); color: #5eead4; }
      .deepguard-pill-badge.dg-ai { border-color: rgba(239, 68, 68, 0.85); color: #fca5a5; }
      .deepguard-pill-badge.dg-warn { border-color: rgba(234, 179, 8, 0.75); color: #fde047; }
    `;
    document.head.appendChild(style);
  }

  function ensureBadge(mediaEl, session) {
    if (session.badge && session.badge.isConnected) return session.badge;
    const parent = mediaEl.parentElement;
    if (!parent) return null;
    if (getComputedStyle(parent).position === "static") {
      parent.style.position = "relative";
    }
    const existing = parent.querySelector(":scope > .deepguard-pill-badge");
    if (existing) {
      session.badge = existing;
      return existing;
    }
    const badge = document.createElement("div");
    badge.className = "deepguard-pill-badge";
    badge.textContent = "🛡️ DeepGuard: Scanning...";
    parent.appendChild(badge);
    session.badge = badge;
    return badge;
  }

  function setBadgeState(session, text, cls = "") {
    if (!session || !session.badge) return;
    session.badge.className = `deepguard-pill-badge ${cls}`.trim();
    session.badge.textContent = text;
  }

  function getSourceKey(mediaEl) {
    return mediaEl.currentSrc || mediaEl.src || "";
  }

  function getOrCreateSession(mediaEl) {
    const isVideo = mediaEl.tagName === "VIDEO";
    const srcKey = getSourceKey(mediaEl);
    let session = elementSessions.get(mediaEl);

    if (session && session.sourceKey === srcKey) {
      return session;
    }

    if (session && session.postId) {
      postMappings.delete(session.postId);
    }

    const postId = crypto.randomUUID();
    session = {
      postId,
      sourceKey: srcKey,
      badge: session ? session.badge : null,
      lastVerdict: null,
      lastCaptureTime: 0,
      captureInFlight: false,
      status: "idle",
      isVideo,
      tainted: false,
    };

    if (!mediaEl.crossOrigin && srcKey) {
      try {
        mediaEl.crossOrigin = "anonymous";
      } catch (_) {}
    }

    elementSessions.set(mediaEl, session);
    if (postMappings.size >= CONFIG.MAX_POST_MAPPINGS) {
      const oldestKey = postMappings.keys().next().value;
      postMappings.delete(oldestKey);
    }
    postMappings.set(postId, { mediaEl, session });
    ensureBadge(mediaEl, session);
    setBadgeState(session, "🛡️ DeepGuard: Scanning...");
    return session;
  }

  function handleServerMessage(data) {
    const entry = postMappings.get(data.post_id);
    if (!entry) return;
    const { session } = entry;

    if (data.label === "NO_FACE") {
      if (!session.lastVerdict) {
        setBadgeState(session, "🛡️ DeepGuard: No Face", "dg-warn");
      }
      return;
    }

    if (typeof data.ai_probability !== "number") return;

    const isAi = data.label === "AI";
    const confPct = Math.round((isAi ? data.ai_probability : 1 - data.ai_probability) * 100);
    const prefix = isAi ? `⚠️ AI Generated — ${confPct}%` : `✅ Real Human — ${confPct}%`;
    const cls = isAi ? "dg-ai" : "dg-real";

    let suffix = " • Visual";
    if (data.stage === "rppg_verified" && typeof data.pulse_coherence === "number") {
      suffix = ` • Pulse ${Math.round(data.pulse_coherence * 100)}%`;
    } else if (data.stage === "stage2_unavailable") {
      suffix = " • Visual";
    }

    session.lastVerdict = { text: `${prefix}${suffix}`, cls };
    setBadgeState(session, session.lastVerdict.text, session.lastVerdict.cls);
  }

  function connectSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    try {
      ws = new WebSocket(CONFIG.WS_URL);
      ws.binaryType = "arraybuffer";
    } catch (_) {
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      selectActiveVideo();
    };

    ws.onmessage = (evt) => {
      try {
        handleServerMessage(JSON.parse(evt.data));
      } catch (_) {}
    };

    ws.onerror = () => {};

    ws.onclose = () => {
      stopStreaming();
      for (const { session } of postMappings.values()) {
        if (!session.lastVerdict) {
          setBadgeState(session, "🛡️ DeepGuard: Backend Offline", "dg-warn");
        }
      }
      scheduleReconnect();
    };
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      connectSocket();
    }, CONFIG.RECONNECT_DELAY_MS);
  }

  async function captureAndSend(mediaEl, session) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (ws.bufferedAmount > CONFIG.MAX_WS_BUFFERED_BYTES) return;
    if (session.captureInFlight || session.tainted) return;

    const srcW = session.isVideo ? mediaEl.videoWidth : mediaEl.naturalWidth;
    const srcH = session.isVideo ? mediaEl.videoHeight : mediaEl.naturalHeight;
    if (!srcW || !srcH) return;

    const scale = Math.min(1.0, CONFIG.CAPTURE_WIDTH / srcW);
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    session.captureInFlight = true;
    const capturedPostId = session.postId;
    const capturedSrc = session.sourceKey;

    try {
      canvas.width = dstW;
      canvas.height = dstH;
      ctx.drawImage(mediaEl, 0, 0, dstW, dstH);

      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", CONFIG.JPEG_QUALITY)
      );
      if (!blob || blob.size === 0) return;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (session.postId !== capturedPostId || getSourceKey(mediaEl) !== capturedSrc) return;

      const idBytes = new TextEncoder().encode(capturedPostId);
      if (idBytes.length !== 36) return;
      const imgBytes = new Uint8Array(await blob.arrayBuffer());
      const packet = new Uint8Array(37 + imgBytes.length);
      packet.set(idBytes, 0);
      packet.set([session.isVideo ? 1 : 0], 36);
      packet.set(imgBytes, 37);
      ws.send(packet.buffer);
      session.lastCaptureTime = performance.now();
    } catch (err) {
      if (err && err.name === "SecurityError") {
        session.tainted = true;
        setBadgeState(session, "🛡️ DeepGuard: Media Access Restricted", "dg-warn");
      }
    } finally {
      session.captureInFlight = false;
    }
  }

  function stopStreaming() {
    if (captureTimer) {
      clearInterval(captureTimer);
      captureTimer = null;
    }
    if (vfcHandle !== null && activeVideoEl && activeVideoEl.cancelVideoFrameCallback) {
      activeVideoEl.cancelVideoFrameCallback(vfcHandle);
      vfcHandle = null;
    }
    activeVideoEl = null;
  }

  function startStreaming(videoEl) {
    if (activeVideoEl === videoEl) return;
    stopStreaming();
    activeVideoEl = videoEl;
    const intervalMs = 1000 / CONFIG.TARGET_FPS;

    const tick = () => {
      if (activeVideoEl !== videoEl || !videoEl.isConnected) {
        stopStreaming();
        return;
      }
      const session = getOrCreateSession(videoEl);
      if (!videoEl.paused && !videoEl.ended && videoEl.readyState >= 2) {
        if (performance.now() - session.lastCaptureTime >= intervalMs * 0.9) {
          captureAndSend(videoEl, session);
        }
      }
      if (videoEl.requestVideoFrameCallback) {
        vfcHandle = videoEl.requestVideoFrameCallback(tick);
      }
    };

    if (videoEl.requestVideoFrameCallback) {
      vfcHandle = videoEl.requestVideoFrameCallback(tick);
    } else {
      captureTimer = setInterval(tick, intervalMs);
    }
  }

  function selectActiveVideo() {
    let bestEl = null;
    let bestScore = -1;

    for (const [el, ratio] of visibleRatios.entries()) {
      if (!el.isConnected || el.tagName !== "VIDEO" || ratio < CONFIG.INTERSECTION_START) continue;
      const rect = el.getBoundingClientRect();
      const area = rect.width * rect.height;
      const playingBonus = !el.paused && !el.ended ? 1.5 : 1.0;
      const score = ratio * area * playingBonus;
      if (score > bestScore) {
        bestScore = score;
        bestEl = el;
      }
    }

    if (bestEl) {
      startStreaming(bestEl);
    } else if (activeVideoEl) {
      const curRatio = visibleRatios.get(activeVideoEl) || 0;
      if (curRatio < CONFIG.INTERSECTION_STOP || !activeVideoEl.isConnected) {
        stopStreaming();
      }
    }
  }

  const intersectionObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const el = entry.target;
        visibleRatios.set(el, entry.intersectionRatio);
        if (entry.intersectionRatio >= CONFIG.INTERSECTION_START) {
          const session = getOrCreateSession(el);
          if (!session.isVideo && session.status === "idle") {
            session.status = "sent";
            if (el.complete && el.naturalWidth > 0) {
              captureAndSend(el, session);
            } else {
              el.addEventListener("load", () => captureAndSend(el, session), { once: true });
            }
          }
        }
      }
      selectActiveVideo();
    },
    { threshold: [0.3, 0.65] }
  );

  function scanDOM() {
    const mediaEls = document.querySelectorAll("video, article img");
    for (const el of mediaEls) {
      if (el.tagName === "IMG" && el.closest("article")?.querySelector("video")) {
        continue;
      }
      if (!visibleRatios.has(el)) {
        visibleRatios.set(el, 0);
        intersectionObserver.observe(el);
      }
    }
  }

  const mutationObserver = new MutationObserver(() => {
    if (scanTimer) return;
    scanTimer = setTimeout(() => {
      scanTimer = null;
      scanDOM();
    }, 250);
  });

  window.addEventListener("pagehide", () => {
    stopStreaming();
    intersectionObserver.disconnect();
    mutationObserver.disconnect();
    if (ws) ws.close();
  });

  injectStyles();
  connectSocket();
  scanDOM();
  mutationObserver.observe(document.body, { childList: true, subtree: true });
})();
