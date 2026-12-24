/* The Live page.
 *
 * It listens to one stream (/live/stream): a small message for every look the
 * tracker takes, a dozen a second. Each message is numbers -- body points,
 * head angles, labels. No picture. Three things are drawn from them:
 *
 *   the stage    a figure made of the body points, with a fading trail of
 *                where it just was and a beam for where the head points;
 *   the tape     a chart-recorder strip: head left/right and up/down as pen
 *                traces, and under them one band saying what each second was;
 *   the moments  the same thing in words, newest first.
 *
 * No library, no build step, nothing fetched from anywhere but this server.
 */
(() => {
  "use strict";
  const root = document.getElementById("live-root");
  if (!root) return;

  const $ = (id) => document.getElementById(id);
  const el = {
    state: $("now-state"), forLine: $("now-for"), also: $("now-also"),
    focus: $("focus-streak"), recorded: $("recorded-as"),
    moveBar: $("move-bar"), moveText: $("move-text"),
    pause: $("pause-btn"), recentre: $("recentre-btn"), note: $("control-note"),
    stage: $("stage"), stageNote: $("stage-note"), stageRate: $("stage-rate"),
    tape: $("tape"), moments: $("moments"), momentsEmpty: $("moments-empty"),
  };
  const LIMIT = { yaw: +root.dataset.yawLimit || 20, pitch: +root.dataset.pitchLimit || 16 };
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

  // ---- what we know -------------------------------------------------------
  let latest = null;          // the newest message
  let latestAt = -1e9;        // performance.now() when it arrived
  let everHeard = root.dataset.running === "yes";
  const samples = [];         // {t, yaw, pitch, gaze} one per message while watching
  const runs = [];            // finished runs {track, kind, start, end}, oldest first
  const seenRuns = new Set();
  let past = {};              // kind -> "Looked left"
  let windowS = 120;
  const KEEP_MS = 16 * 60 * 1000;

  // ---- colours come from the stylesheet, so both themes just work ----------
  let ink = {};
  function readInk() {
    const s = getComputedStyle(document.documentElement);
    // A colour the stylesheet does not name must still be a colour: the canvas
    // refuses an empty one, and one refusal would stop the whole drawing.
    const v = (n, or) => s.getPropertyValue(n).trim() || or;
    ink = {
      line: v("--ink", "#e8eef8"), soft: v("--ink-2", "#a6b8d4"),
      rule: v("--rule", "#27466f"), faint: v("--rule-faint", "#153258"),
      signal: v("--signal", "#ffb224"), good: v("--productive", "#22b98a"),
      mid: v("--neutral", "#6c9df5"), bad: v("--wasted", "#dd4238"),
      well: v("--well", "#071a33"), font: v("--font-figures", "sans-serif"),
    };
  }
  readInk();
  matchMedia("(prefers-color-scheme: light)").addEventListener("change", readInk);

  // ---- small helpers ------------------------------------------------------
  const pad = (n) => String(n).padStart(2, "0");
  const clock = (ms) => {
    const d = new Date(ms);
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  };
  const span = (ms) => {
    const s = Math.max(0, Math.round(ms / 1000));
    if (s < 60) return `${s} s`;
    const m = Math.floor(s / 60);
    if (m < 60) return `${m} min ${s % 60} s`;
    return `${Math.floor(m / 60)} h ${m % 60} min`;
  };
  const stopwatch = (ms) => {
    const s = Math.max(0, Math.floor(ms / 1000));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
  };
  const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

  // ---- the stream ---------------------------------------------------------
  // Only while this page can be seen. The tracker looks more often while a
  // page is listening; a tab left open in the background must not keep it at
  // that all day.
  let source = null;
  function listen() {
    if (source || document.hidden) return;
    source = new EventSource("/live/stream");
    source.onmessage = hear;
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (source) { source.close(); source = null; }
    } else {
      listen();
      haveTrace = false;  // fetch what the chart missed while the tab was away
      refresh();
    }
  });
  function hear(e) {
    let m;
    try { m = JSON.parse(e.data); } catch { return; }
    latest = m;
    latestAt = performance.now();
    everHeard = true;
    if (m.watching) {
      samples.push({ t: m.t, yaw: m.yaw, pitch: m.pitch, gaze: m.gaze });
      const cutoff = m.t - KEEP_MS;
      while (samples.length && samples[0].t < cutoff) samples.shift();
      aimFigure(m);
    } else {
      figure.target = null;
    }
    if (m.forget && m.forget.length) { applyForgets(m.forget); refresh(); }
    if (m.events && m.events.length) addRuns(m.events);
    describe();
  }

  /* The user deleted a span of history: stop showing it. Each notice is
     [start, end, when], in ms; a missing start or end means "no limit", and a
     deletion never reaches past the moment it was made. Safe to repeat. */
  function applyForgets(list) {
    let changed = false;
    for (const [start, end, at] of list) {
      const low = start ?? -Infinity, high = Math.min(end ?? Infinity, at);
      for (let i = samples.length - 1; i >= 0; i--) {
        if (samples[i].t >= low && samples[i].t <= high) samples.splice(i, 1);
      }
      for (let i = runs.length - 1; i >= 0; i--) {
        const r = runs[i];
        if (r.end > low && r.start < high) {
          seenRuns.delete(`${r.track}|${r.kind}|${r.start}`);
          runs.splice(i, 1);
          changed = true;
        }
      }
    }
    if (changed) listMoments();
  }

  function addRuns(list) {
    let added = false;
    for (const r of list) {
      const key = `${r.track}|${r.kind}|${r.start}`;
      if (seenRuns.has(key) || r.end <= r.start) continue;
      seenRuns.add(key);
      runs.push(r);
      added = true;
    }
    if (!added) return;
    runs.sort((a, b) => a.end - b.end);
    const cutoff = Date.now() - KEEP_MS;
    while (runs.length && runs[0].end < cutoff) {
      const old = runs.shift();
      seenRuns.delete(`${old.track}|${old.kind}|${old.start}`);
    }
    listMoments();
  }

  // ---- words --------------------------------------------------------------
  function headline(m) {
    if (m.cam === "stopped") return ["DeskWatch has stopped", "Start it again with uv run deskwatch start."];
    if (m.paused) return ["Paused", "The camera is off. Nothing is being watched or recorded."];
    if (!m.watching) {
      if (m.cam === "covered") return ["The lens is covered", "Counted as paused, never as away."];
      if (m.cam === "dark") return ["Too dark to see", "Nothing is assumed about what happens in the dark."];
      if (m.cam === "disconnected" || m.cam === "busy")
        return ["No camera", "It may be unplugged or in use by another app. Trying again by itself."];
      return ["Waiting for the camera", ""];
    }
    const since = (ms) => (ms ? `for ${span(Date.now() - ms)}` : "");
    const phone = m.actions.indexOf("phone");
    if (m.gaze === "absent") return ["Nobody in view", since(m.gaze_since)];
    if (phone >= 0) return ["On your phone", since(m.action_since[phone])];
    const drink = m.actions.indexOf("drinking");
    if (drink >= 0) return ["Having a drink", since(m.action_since[drink])];
    if (!m.calibrated && m.gaze === "screen")
      return ["Facing the screen", "Learning which way you usually face."];
    return [m.gaze_label, since(m.gaze_since)];
  }

  function describe() {
    const m = latest;
    const silent = performance.now() - latestAt > 3000;
    if (!m || silent) {
      if (everHeard && m) {
        setText(el.state, "No signal from the tracker");
        setText(el.forLine, "It may be restarting. This page picks up again by itself.");
      }
      el.also.replaceChildren();
      root.dataset.gaze = "none";
      return;
    }
    const [title, sub] = headline(m);
    setText(el.state, title);
    setText(el.forLine, sub);
    root.dataset.gaze = m.watching ? m.gaze : "none";

    // Everything else that is true right now, as plain words.
    const words = [];
    if (m.watching) {
      m.actions.forEach((a, i) => {
        if (a === "phone" || (a === "drinking" && title === "Having a drink")) return;
        words.push(`${m.action_labels[i]}, ${span(Date.now() - m.action_since[i])}`);
      });
      if (m.actions.includes("phone") && m.gaze !== "absent") words.unshift(m.gaze_label);
      if (m.posture && m.posture !== "unknown" && !m.actions.includes("standing")) words.push(m.posture[0].toUpperCase() + m.posture.slice(1));
      if (m.people > 1) words.push(`${m.people} people in view`);
    }
    const have = [...el.also.children].map((li) => li.textContent);
    if (have.join("|") !== words.join("|")) {
      el.also.replaceChildren(...words.map((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        return li;
      }));
    }

    setText(el.focus, m.watching && m.focus_since ? stopwatch(Date.now() - m.focus_since) : "0:00");
    if (m.activity) {
      const since = m.activity.since ? ` since ${clock(m.activity.since).slice(0, 5)}` : "";
      setText(el.recorded, m.activity.label + since);
    } else if (!m.watching) {
      setText(el.recorded, m.paused ? "Paused" : "Nothing");
    }
    const move = m.watching ? m.move || 0 : 0;
    el.moveBar.style.width = `${Math.round(move * 100)}%`;
    setText(el.moveText, move > 0.5 ? "moving a lot" : move > 0.12 ? "moving" : "still");

    if (m.watching) setText(el.stageRate, `${m.fps.toFixed(0)} looks a second, ${m.ms} ms each`);
    else setText(el.stageRate, "");

    setText(el.pause, m.paused ? "Resume" : "Pause");
    el.pause.disabled = m.cam === "stopped";
    el.recentre.disabled = !m.watching;
  }
  setInterval(describe, 250);

  function listMoments() {
    // Newest first by when each began: that is the time shown beside it.
    const newest = runs.slice(-120).sort((a, b) => b.start - a.start || b.end - a.end).slice(0, 80);
    el.momentsEmpty.hidden = newest.length > 0;
    el.moments.replaceChildren(...newest.map((r) => {
      const li = document.createElement("li");
      li.dataset.kind = r.kind;
      li.dataset.counts = countsAs(r);
      const when = document.createElement("time");
      when.textContent = clock(r.start);
      when.dateTime = new Date(r.start).toISOString();
      const what = document.createElement("span");
      what.className = "what";
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.setAttribute("aria-hidden", "true");
      what.append(dot, past[r.kind] || r.kind);
      const how = document.createElement("span");
      how.className = "dur num";
      how.textContent = span(r.end - r.start);
      li.append(when, what, how);
      return li;
    }));
  }

  /* What a run counts as, in the page's one colour language. */
  function countsAs(r) {
    if (r.kind === "phone") return "wasted";
    if (r.track === "action") return "neutral";
    if (r.kind === "screen") return "productive";
    if (r.kind === "turned" || r.kind === "unseen") return "unknown";
    if (r.kind === "absent") return "none";
    return "neutral";
  }

  // ---- controls -----------------------------------------------------------
  async function command(name, said) {
    setText(el.note, "");
    try {
      const res = await fetch(`/live/command/${name}`, { method: "POST" });
      const body = await res.json();
      setText(el.note, body.ok ? said : `Not done: ${body.error}.`);
    } catch {
      setText(el.note, "Could not reach DeskWatch.");
    }
  }
  el.pause.addEventListener("click", () => {
    const paused = latest && latest.paused;
    command(paused ? "resume" : "pause", paused ? "Resuming." : "Pausing. The camera will switch off.");
  });
  el.recentre.addEventListener("click", () =>
    command("recentre", "Done. The way you are facing now counts as the screen."));
  document.querySelectorAll(".seg [data-window]").forEach((b) =>
    b.addEventListener("click", () => {
      windowS = +b.dataset.window;
      document.querySelectorAll(".seg [data-window]").forEach((o) =>
        o.setAttribute("aria-pressed", String(o === b)));
    }));

  // ---- what happened before the page opened, and today's totals -------------
  let haveTrace = false;
  async function refresh() {
    try {
      const res = await fetch(haveTrace ? "/live/recent" : "/live/recent?trace=1", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      past = data.labels.past;
      if (data.trace) {
        // The chart's pen lines from before this page opened, or from while
        // its tab was hidden: whatever falls outside what the page has.
        const have = new Set(samples.map((p) => p.t));
        const first = samples.length ? samples[0].t : Infinity;
        const last = samples.length ? samples[samples.length - 1].t : -Infinity;
        let gapFrom = -Infinity, gapTo = -Infinity;  // the longest hole inside
        for (let i = 1; i < samples.length; i++) {
          if (samples[i].t - samples[i - 1].t > gapTo - gapFrom) {
            gapFrom = samples[i - 1].t; gapTo = samples[i].t;
          }
        }
        if (gapTo - gapFrom < 2000) gapFrom = gapTo = -Infinity;
        for (const p of data.trace) {
          const outside = p[0] < first || p[0] > last || (p[0] > gapFrom && p[0] < gapTo);
          if (outside && !have.has(p[0])) samples.push({ t: p[0], yaw: p[1], pitch: p[2] });
        }
        samples.sort((a, b) => a.t - b.t);
        haveTrace = true;
      }
      applyForgets(data.forgets || []);
      addRuns(data.runs);
      listMoments();
      const f = data.focus;
      setText($("t-focused"), f.focused);
      setText($("t-share"), `${f.share_pct}% of ${f.watched} in view`);
      setText($("t-longest"), f.longest);
      setText($("t-aways"), String(f.look_aways));
      setText($("t-phone"), String(f.phone_pickups));
      setText($("t-phone-time"), `pick-ups, ${f.phone} in hand`);
      if (!latest && !data.status.running) {
        setText(el.state, "DeskWatch is not running");
      }
    } catch { /* the page keeps what it has */ }
  }
  refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 15000);
  listen();

  // ---- canvases -----------------------------------------------------------
  function fit(canvas) {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(box.width * dpr)), h = Math.max(1, Math.round(box.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [ctx, box.width, box.height];
  }

  // ---- the stage ----------------------------------------------------------
  const BONES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12],
                 [11, 13], [13, 15], [12, 14], [14, 16]];
  const figure = { target: null, shown: null, trail: [], trailAt: 0, last: 0 };

  function aimFigure(m) {
    figure.target = m.kp ? { kp: m.kp, aspect: m.aspect || 16 / 9, m } : null;
  }

  function easeFigure(now) {
    const t = figure.target;
    if (!t) { figure.shown = null; figure.trail = []; return; }
    const dt = Math.min(0.1, (now - figure.last) / 1000);
    const k = reducedMotion.matches ? 1 : 1 - Math.exp(-dt / 0.055);
    if (!figure.shown || figure.shown.length !== t.kp.length) {
      figure.shown = t.kp.map((p) => p.slice());
    } else {
      t.kp.forEach((p, i) => {
        const s = figure.shown[i];
        if (s[2] < 0.3 || p[2] < 0.3) { s[0] = p[0]; s[1] = p[1]; }
        else { s[0] += (p[0] - s[0]) * k; s[1] += (p[1] - s[1]) * k; }
        s[2] = p[2];
      });
    }
    if (!reducedMotion.matches && now - figure.trailAt > 70) {
      figure.trail.push(figure.shown.map((p) => p.slice()));
      if (figure.trail.length > 12) figure.trail.shift();
      figure.trailAt = now;
    }
  }

  function drawStage(now) {
    const [ctx, W, H] = fit(el.stage);
    ctx.clearRect(0, 0, W, H);

    // Drawing paper: a fine grid and a heavier one, and marks at the corners.
    ctx.lineWidth = 1;
    for (const [step, colour] of [[24, ink.faint], [120, ink.rule]]) {
      ctx.strokeStyle = colour;
      ctx.beginPath();
      for (let x = (W / 2) % step; x < W; x += step) { ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, H); }
      for (let y = (H / 2) % step; y < H; y += step) { ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(W, Math.round(y) + 0.5); }
      ctx.stroke();
    }

    easeFigure(now);
    figure.last = now;
    const t = figure.target;
    if (!t || !figure.shown) {
      const m = latest;
      const live = m && performance.now() - latestAt < 3000;
      const words = !live ? "No signal" : m.paused ? "Paused" : m.watching ? "Nobody in view" : "";
      ctx.fillStyle = ink.soft;
      ctx.font = `500 ${Math.round(Math.max(18, W / 34))}px ${ink.font}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(words, W / 2, H / 2);
      return;
    }

    // Fit the camera's shape inside the stage, mirrored: your left is on the left.
    const scale = Math.min(W / t.aspect, H);
    const fw = scale * t.aspect, fh = scale, ox = (W - fw) / 2, oy = (H - fh) / 2;
    const X = (x) => ox + (1 - x) * fw, Y = (y) => oy + y * fh;
    const m = t.m;

    // Things: phone, cup, laptop... as dashed outlines with their names.
    ctx.font = `500 13px ${ink.font}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    for (const o of m.objects || []) {
      const x1 = X(o.b[2]), x2 = X(o.b[0]), y1 = Y(o.b[1]), y2 = Y(o.b[3]);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = o.n === "phone" ? ink.bad : ink.soft;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);
      ctx.fillStyle = o.n === "phone" ? ink.bad : ink.soft;
      ctx.fillText(o.n, x1 + 2, y1 - 3);
    }
    for (const b of m.others || []) {
      ctx.setLineDash([2, 5]);
      ctx.strokeStyle = ink.soft;
      ctx.lineWidth = 1;
      ctx.strokeRect(X(b[2]), Y(b[1]), X(b[0]) - X(b[2]), Y(b[3]) - Y(b[1]));
      ctx.setLineDash([]);
    }

    // Where the body just was, fading: slow movements leave a close trail,
    // fast ones a wide one.
    figure.trail.forEach((kp, i) => {
      drawBody(ctx, kp, X, Y, 0.05 + 0.22 * (i / figure.trail.length), 1.25, false);
    });
    drawBody(ctx, figure.shown, X, Y, 1, 3, true);
    drawHead(ctx, figure.shown, X, Y, fh, m);
    drawAim(ctx, W, m);
  }

  /* The aim square, top right: where the head points, as a dot on a target.
     The dashed box is "facing the screen"; outside it a look counts as a look.
     Mirrored like the figure, so turning to your left moves the dot left. */
  function drawAim(ctx, W, m) {
    const S = Math.max(92, Math.min(156, W * 0.19));
    const x0 = W - S - 14, y0 = 14, cx = x0 + S / 2, cy = y0 + S / 2, half = S / 2 - 16;
    const FULL = { yaw: 60, pitch: 45 };
    const px = (yaw) => cx - Math.max(-1, Math.min(1, yaw / FULL.yaw)) * half;
    const py = (pitch) => cy + Math.max(-1, Math.min(1, pitch / FULL.pitch)) * half;

    ctx.globalAlpha = 0.86;
    ctx.fillStyle = ink.well;
    ctx.fillRect(x0, y0, S, S);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
    ctx.strokeStyle = ink.rule;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, S - 1, S - 1);
    ctx.beginPath();
    ctx.moveTo(x0 + 16, Math.round(cy) + 0.5); ctx.lineTo(x0 + S - 16, Math.round(cy) + 0.5);
    ctx.moveTo(Math.round(cx) + 0.5, y0 + 16); ctx.lineTo(Math.round(cx) + 0.5, y0 + S - 16);
    ctx.stroke();

    const bw = half * LIMIT.yaw / FULL.yaw, bh = half * LIMIT.pitch / FULL.pitch;
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = ink.soft;
    ctx.strokeRect(Math.round(cx - bw) + 0.5, Math.round(cy - bh) + 0.5, Math.round(bw * 2), Math.round(bh * 2));
    ctx.setLineDash([]);

    ctx.fillStyle = ink.soft;
    ctx.font = `12px ${ink.font}`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";  ctx.fillText("left", x0 + 5, cy - 9);
    ctx.textAlign = "right"; ctx.fillText("right", x0 + S - 5, cy - 9);
    ctx.textAlign = "center";
    ctx.fillText("up", cx + 13, y0 + 10);
    ctx.fillText("down", cx + 19, y0 + S - 10);

    if (m.yaw == null || m.pitch == null) {
      // No face to measure: say so instead of leaving a dot where it last was.
      ctx.fillText(m.head && m.head.view === "back" ? "back of head" : "face not seen", cx, cy + bh + 14);
      return;
    }
    // Where it has just been, fading; then where it is.
    const from = m.t - 1500;
    ctx.fillStyle = ink.soft;
    for (let i = samples.length - 1; i >= 0 && samples[i].t >= from; i--) {
      const s = samples[i];
      if (s.yaw == null || s.pitch == null) continue;
      ctx.globalAlpha = 0.5 * (1 - (m.t - s.t) / 1500);
      ctx.beginPath();
      ctx.arc(px(s.yaw), py(s.pitch), 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = m.gaze === "screen" ? ink.line : ink.signal;
    ctx.beginPath();
    ctx.arc(px(m.yaw), py(m.pitch), 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = ink.well;
    ctx.stroke();
  }

  function drawBody(ctx, kp, X, Y, alpha, width, joints) {
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = ink.line;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [a, b] of BONES) {
      if (!kp[a] || !kp[b] || kp[a][2] < 0.3 || kp[b][2] < 0.3) continue;
      ctx.moveTo(X(kp[a][0]), Y(kp[a][1]));
      ctx.lineTo(X(kp[b][0]), Y(kp[b][1]));
    }
    ctx.stroke();
    if (joints) {
      ctx.fillStyle = ink.well;
      for (let i = 5; i < kp.length; i++) {
        if (kp[i][2] < 0.3) continue;
        ctx.beginPath();
        ctx.arc(X(kp[i][0]), Y(kp[i][1]), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawHead(ctx, kp, X, Y, fh, m) {
    const ok = (i) => kp[i] && kp[i][2] >= 0.35;
    const P = (i) => [X(kp[i][0]), Y(kp[i][1])];
    let centre = null, radius = 0;
    if (ok(3) && ok(4)) {
      const a = P(3), b = P(4);
      centre = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      radius = Math.hypot(a[0] - b[0], a[1] - b[1]) * 0.62;
    } else if (ok(1) && ok(2)) {
      const a = P(1), b = P(2);
      centre = ok(0) ? P(0) : [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      radius = Math.hypot(a[0] - b[0], a[1] - b[1]) * 1.5;
    } else if (ok(0)) {
      centre = P(0);
    }
    if (ok(5) && ok(6)) {
      const a = P(5), b = P(6);
      const shoulders = Math.hypot(a[0] - b[0], a[1] - b[1]);
      radius = Math.max(radius, shoulders * 0.2);
      if (!centre && m.head && m.head.view === "back")
        centre = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - shoulders * 0.55];
      if (centre) {
        // A neck, so the head belongs to the body.
        ctx.strokeStyle = ink.line;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        ctx.lineTo(centre[0], centre[1] + radius);
        ctx.stroke();
      }
    }
    if (!centre) return;
    radius = Math.max(radius, fh * 0.03);

    const away = m.gaze !== "screen";
    ctx.lineWidth = 3;
    ctx.strokeStyle = ink.line;
    ctx.fillStyle = ink.well;
    ctx.beginPath();
    ctx.arc(centre[0], centre[1], radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // The beam: which way the head points. Short and round when it points at
    // the screen (at you); long and coloured when it points somewhere else.
    const yaw = (m.yaw ?? (m.head ? m.head.yaw : 0) ?? 0) * Math.PI / 180;
    const pitch = (m.pitch ?? 0) * Math.PI / 180;
    let vx = -Math.sin(Math.max(-1.4, Math.min(1.4, yaw))), vy = Math.sin(pitch);
    if (m.head && m.head.view === "profile") { vx = m.head.yaw > 0 ? -1 : 1; vy = 0; }
    const size = Math.min(1, Math.hypot(vx, vy) / 0.85);
    ctx.strokeStyle = ctx.fillStyle = away ? ink.signal : ink.line;
    if (m.head && m.head.view === "back") {
      ctx.setLineDash([3, 5]);
      ctx.beginPath();
      ctx.arc(centre[0], centre[1], radius * 0.55, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (size < 0.14) {
      ctx.beginPath();
      ctx.arc(centre[0], centre[1], radius * 0.2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      const n = Math.hypot(vx, vy), ux = vx / n, uy = vy / n;
      const from = radius * 0.2, to = radius * (1.15 + 3.4 * size);
      const half = radius * (0.1 + 0.5 * size);
      const tip = [centre[0] + ux * to, centre[1] + uy * to];
      const g = ctx.createLinearGradient(centre[0], centre[1], tip[0], tip[1]);
      g.addColorStop(0, away ? ink.signal : ink.line);
      g.addColorStop(1, "transparent");
      ctx.fillStyle = g;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.moveTo(centre[0] + ux * from, centre[1] + uy * from);
      ctx.lineTo(tip[0] - uy * half, tip[1] + ux * half);
      ctx.lineTo(tip[0] + uy * half, tip[1] - ux * half);
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    // Hands doing something are marked: at the face, or raised.
    for (const hand of m.hands || []) {
      if (!hand.face && !hand.up) continue;
      const i = hand.s === "left" ? 9 : 10;
      if (!kp[i] || kp[i][2] < 0.3) continue;
      ctx.strokeStyle = ink.signal;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(X(kp[i][0]), Y(kp[i][1]), 11, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // ---- the tape -----------------------------------------------------------
  function drawTape() {
    const [ctx, W, H] = fit(el.tape);
    ctx.clearRect(0, 0, W, H);
    const now = Date.now();
    const gutter = 52, right = 10;
    const span_ms = windowS * 1000;
    const x = (t) => gutter + (W - gutter - right) * (1 - (now - t) / span_ms);
    const lanes = {
      yaw: [8, H * 0.36], pitch: [H * 0.40, H * 0.27], band: [H * 0.72, H * 0.13],
    };
    const axisY = lanes.band[0] + lanes.band[1];

    // Time lines: every ten seconds (or minute), heavier on the minute.
    const minor = windowS <= 120 ? 10000 : 60000;
    const major = windowS <= 120 ? 60000 : 120000;
    ctx.font = `12px ${ink.font}`;
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    for (let t = Math.ceil((now - span_ms) / minor) * minor; t <= now; t += minor) {
      const px = Math.round(x(t)) + 0.5;
      const big = t % major === 0;
      ctx.strokeStyle = big ? ink.rule : ink.faint;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, 4);
      ctx.lineTo(px, axisY + (big ? 8 : 4));
      ctx.stroke();
      if (big && px > gutter + 24 && px < W - right - 62) {
        ctx.fillStyle = ink.soft;
        ctx.fillText(clock(t).slice(0, 5), px, axisY + 11);
      }
    }
    // One small mark per second: every second is on the tape.
    if (windowS <= 120) {
      ctx.strokeStyle = ink.rule;
      ctx.beginPath();
      for (let t = Math.ceil((now - span_ms) / 1000) * 1000; t <= now; t += 1000) {
        const px = Math.round(x(t)) + 0.5;
        ctx.moveTo(px, axisY);
        ctx.lineTo(px, axisY + 3);
      }
      ctx.stroke();
    }

    trace(ctx, x, lanes.yaw, "yaw", LIMIT.yaw, 60, ["left", "right"], now - span_ms);
    trace(ctx, x, lanes.pitch, "pitch", LIMIT.pitch, 45, ["up", "down"], now - span_ms, true);

    // The band: what each second was.
    const [by, bh] = lanes.band;
    const live = latest && latest.watching && performance.now() - latestAt < 3000;
    const all = runs.slice();
    if (live) {
      all.push({ track: "gaze", kind: latest.gaze, start: latest.gaze_since, end: now });
      latest.actions.forEach((a, i) =>
        all.push({ track: "action", kind: a, start: latest.action_since[i], end: now }));
    }
    for (const r of all) {
      if (r.end < now - span_ms) continue;
      const x1 = Math.max(gutter, x(r.start)), x2 = Math.min(W - right, x(r.end));
      if (x2 <= x1) continue;
      const w = Math.max(1, x2 - x1 - (x2 - x1 > 3 ? 1 : 0));
      if (r.track === "gaze") {
        const c = countsAs(r);
        if (c === "none") continue;
        if (c === "unknown") {
          ctx.strokeStyle = ink.soft;
          ctx.lineWidth = 1;
          ctx.strokeRect(x1 + 0.5, by + 0.5, Math.max(1, w - 1), bh - 1);
        } else {
          ctx.fillStyle = c === "productive" ? ink.good : ink.mid;
          ctx.fillRect(x1, by, w, bh);
        }
      } else if (r.kind === "phone") {
        ctx.fillStyle = ink.bad;
        ctx.fillRect(x1, by - 7, w, 5);
      }
    }
    ctx.fillStyle = ink.soft;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("each", 4, by + bh / 2 - 7);
    ctx.fillText("second", 4, by + bh / 2 + 7);

    // Now.
    const nx = Math.round(x(now)) - 0.5;
    ctx.strokeStyle = ink.signal;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(nx, 4);
    ctx.lineTo(nx, axisY + 8);
    ctx.stroke();
    ctx.fillStyle = ink.signal;
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText("now", nx - 2, axisY + 11);
  }

  /* One pen trace: a value over time around a centre line, with the limits
     past which a look counts as a look drawn as dashes. */
  function trace(ctx, x, [top, height], key, limit, full, names, from, flip) {
    const mid = top + height / 2, half = height / 2 - 4;
    const sign = flip ? 1 : -1;  // yaw: left is up. pitch: down is down.
    const y = (v) => mid + sign * Math.max(-1, Math.min(1, v / full)) * half;
    const W = ctx.canvas.clientWidth;

    ctx.strokeStyle = ink.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(52, Math.round(mid) + 0.5);
    ctx.lineTo(W - 10, Math.round(mid) + 0.5);
    ctx.stroke();
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    for (const v of [limit, -limit]) {
      ctx.moveTo(52, Math.round(y(v)) + 0.5);
      ctx.lineTo(W - 10, Math.round(y(v)) + 0.5);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = ink.soft;
    ctx.font = `12px ${ink.font}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(names[0], 4, top + 9);
    ctx.fillText(names[1], 4, top + height - 9);

    // The pen. Lifted wherever there was no head to measure.
    let pen = false, lastT = 0, lastOut = null;
    const stroke = (out) => {
      ctx.strokeStyle = out ? ink.mid : ink.line;
      ctx.lineWidth = out ? 2.5 : 1.5;
      ctx.stroke();
    };
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (const s of samples) {
      if (s.t < from) continue;
      const v = s[key];
      if (v == null || s.t - lastT > 700) { if (pen) stroke(lastOut); ctx.beginPath(); pen = false; }
      lastT = s.t;
      if (v == null) continue;
      const out = Math.abs(v) >= limit;
      const px = x(s.t), py = y(v);
      if (pen && out !== lastOut) { ctx.lineTo(px, py); stroke(lastOut); ctx.beginPath(); ctx.moveTo(px, py); }
      else if (pen) ctx.lineTo(px, py);
      else { ctx.moveTo(px, py); pen = true; }
      lastOut = out;
    }
    if (pen) stroke(lastOut);
  }

  // ---- the clockwork ------------------------------------------------------
  let tapeAt = 0;
  function frame(now) {
    requestAnimationFrame(frame);  // first, so one bad frame never ends the drawing
    if (document.hidden) return;
    drawStage(now);
    if (now - tapeAt > 50) { drawTape(); tapeAt = now; }
  }
  requestAnimationFrame(frame);
})();
