// Plays saved Soniq runs into the real phone app: answers the app's own requests from data.js and moves the rover on
// the picture of the home. No server, no key.
window.DEMO = (() => {
  "use strict";
  const D = window.SONIQ_DEMO, $ = (id) => document.getElementById(id);
  const PX = 100, X = (x) => (x + 5.2) * PX, Y = (y) => (3.2 - y) * PX; // metres to the picture, 10.4 by 6.4 m
  const pad = (n) => String(n).padStart(2, "0");
  let run = null, key = null, start = 0, state = "idle", seq = 0, frame = null, frameAt = null, session = [];
  const reports = { ...D.reports }, pictures = { ...D.pictures };

  // the wait for the camera's words is shortened; everything before it is real time
  const clock = (now) => {
    const t = (now - start) / 1000, [a, b] = run.wait;
    return t <= a ? t : a + ((t - a) * (b - a)) / D.wait_s;
  };
  const length = () => run.wait[0] + D.wait_s;

  function play(k) {
    if (!D.runs[k]) return;
    run = D.runs[k]; key = k; start = Date.now(); state = "running"; frame = null; frameAt = null;
    draw();
  }
  function finish() {
    const end = new Date(), at = start + 1000 * length();
    const id = `${end.getFullYear()}${pad(end.getMonth() + 1)}${pad(end.getDate())}-${pad(end.getHours())}${pad(end.getMinutes())}${pad(end.getSeconds())}-${key}`;
    const rep = { ...run.report };
    if (rep.heard_at) rep.heard_at = start / 1000 + run.events.find((e) => e.phase === "heard").t; // when you heard it, in this replay
    reports[id] = rep; pictures[id] = pictures[run.id];
    session.unshift({ ...run.item, id, when: end.toISOString(), when_ms: at });
    frame = pictures[id]; frameAt = at / 1000;
    state = { id, at, rep };
    draw();
  }

  // what Soniq's own server would answer (soniq/live.py, Hub.snapshot)
  function snapshot() {
    if (state === "running" && Date.now() - start >= length() * 1000) finish();
    const s = { ...D.fresh, seq: ++seq, mode: "cyberwave", place: D.place, needs_sound: false, sounds: D.sounds, auto: true, sim: "running",
      playing: null, busy: false, history: session.concat(D.past).slice(0, 12), frame_at: frameAt, sounds_like: "" };
    if (!run || state === "idle") return s;
    const t = state === "running" ? clock(Date.now()) : 9e9;
    Object.assign(s, { sound: key, playing: key, started_at: start / 1000, audio_source: run.report.audio_source, sounds_like: "" });
    for (const e of run.events) {
      if (e.t > t) break;
      const { t: _, ...rest } = e;
      Object.assign(s, rest);
      if (e.level_db != null && e.phase !== "heard") s.best_db = s.best_db == null ? e.level_db : Math.max(s.best_db, e.level_db);
      if (e.level_db != null) s.levels = [...s.levels, e.level_db];
      if (e.heard_first) s.sounds_like = run.like_first;
      if (e.heard) s.sounds_like = run.like;
    }
    if (state === "running") s.busy = true;
    else if (state === "stopped") Object.assign(s, { phase: "stopped", busy: false, ended_at: Date.now() / 1000 });
    else Object.assign(s, { phase: "found", run_id: state.id, ended_at: state.at / 1000, report: state.rep, estimate: state.rep.estimate });
    return s;
  }

  const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
  async function answer(url, o = {}) {
    const path = String(url).split("?")[0], body = o.body ? JSON.parse(o.body) : {};
    if (path === "/api/state") return json(snapshot());
    if (path === "/api/history") return json(session.concat(D.past));
    if (path === "/api/pick" || path === "/api/listen") { play(body.sound); return json({ ok: true, message: "going" }); }
    if (path === "/api/stop") { if (state === "running") { stoppedAt = clock(Date.now()); state = "stopped"; draw(); } return json({ ok: true }); }
    if (path === "/api/reset" || path === "/api/home") { run = key = null; state = "idle"; frame = frameAt = null; draw(); return json({ ok: true, message: "resetting" }); }
    if (path === "/api/check") return json({ rows: [{ name: "Web demo", ok: true, fix: "", detail: "it replays saved runs, so there's nothing to set up" }] });
    const m = path.match(/^\/runs\/(.+)\.json$/);
    if (m && reports[m[1]]) return json(reports[m[1]]);
    return json({}, 404);
  }

  // ---- the home from above ------------------------------------------------------------------------------------
  let stoppedAt = 0, raf = 0;
  const NAMES = { fire_alarm: ["Fire alarm", "i-bell"], slow_leak: ["Leak", "i-drop"], burst_pipe: ["Burst pipe", "i-drops"], crying_baby: ["Crying baby", "i-baby"] };
  function where(path, t) {
    if (t <= path[0][0]) return path[0].slice(1);
    let i = 1;
    while (i < path.length && path[i][0] < t) i++;
    if (i >= path.length) return path[path.length - 1].slice(1);
    const a = path[i - 1], b = path[i], f = (t - a[0]) / (b[0] - a[0] || 1);
    return [1, 2, 3].map((n) => a[n] + (b[n] - a[n]) * f);
  }
  function put([x, y, yaw]) {
    const r = $("rover").style;
    r.left = (X(x) / 10.4).toFixed(2) + "%"; r.top = (Y(y) / 6.4).toFixed(2) + "%"; r.transform = `translate(-50%,-50%) rotate(${(-yaw).toFixed(1)}deg)`;
  }
  let rayKey = "";
  function draw() {
    clearTimeout(raf);
    const src = $("source");
    for (const b of $("sounds").children) b.setAttribute("aria-pressed", String(b.dataset.key === key));
    if (!run) {
      put([-2, 0, 0]); src.setAttribute("class", ""); $("trail").setAttribute("points", ""); $("rays").innerHTML = rayKey = ""; $("cap").textContent = "";
      return;
    }
    const now = Date.now(), t = state === "running" ? Math.min(clock(now), run.wait[1]) : state === "stopped" ? stoppedAt : run.wait[1];
    put(where(run.path, t));
    src.setAttribute("transform", `translate(${X(run.source[0])} ${Y(run.source[1])})`);
    src.setAttribute("class", state === "running" ? "on" : "");
    $("trail").setAttribute("points", run.path.filter((p) => p[0] <= t).map((p) => X(p[1]).toFixed(0) + "," + Y(p[2]).toFixed(0)).join(" "));
    const last = run.events.filter((e) => e.steps && e.t <= t).pop(), steps = last ? last.steps : [];
    const k = run.id + start + steps.length;
    if (k !== rayKey) {
      rayKey = k;
      $("rays").innerHTML = steps.map((p, i) => {
        const a = (p.bearing * Math.PI) / 180, L = 0.95, w = 0.13, c = Math.cos(a), s = Math.sin(a);
        const q = [[p.x, p.y], [p.x + L * c - w * s, p.y + L * s + w * c], [p.x + L * c + w * s, p.y + L * s - w * c]];
        return `<polygon points="${q.map(([x, y]) => X(x).toFixed(0) + "," + Y(y).toFixed(0)).join(" ")}"${i === steps.length - 1 ? ' class="new"' : ""}/>`;
      }).join("");
    }
    const day = new Date(run.saved_ms).toLocaleDateString([], { month: "short", day: "numeric" });
    $("cap").textContent = state === "running" && t > run.wait[0] ? `Taking the picture. ${Math.round(run.wait[1] - run.wait[0])} s, cut to ${D.wait_s} s here` : `Simulation run from ${day}`;
    if (state === "running") raf = setTimeout(() => requestAnimationFrame(() => { if (state === "running") draw(); }), 33);
  }

  for (const s of D.sounds) {
    const b = document.createElement("button"), [name, icon] = NAMES[s.key] || [s.label, "i-ear"];
    b.type = "button"; b.dataset.key = s.key;
    b.innerHTML = `<svg class="ic"><use href="#${icon}"/></svg>`;
    b.append(name);
    b.onclick = () => { const own = document.querySelector(`#chips [data-key="${s.key}"]`); if (own) own.click(); }; // the app's own picker
    $("sounds").append(b);
  }
  const truth = (open) => {
    if (open && matchMedia("(min-width:900px)").matches) return $("truth").scrollIntoView({ behavior: "smooth", block: "end" }); $("truth").classList.toggle("open", open); (open ? $("truthx") : $("what")).focus({ preventScroll: true }); };
  $("what").onclick = () => truth(true);
  $("truthx").onclick = () => truth(false);
  $("truth").onclick = (e) => { if (e.target.id === "truth") truth(false); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("truth").classList.contains("open")) truth(false); });
  draw();
  return { fetch: answer, frame: () => frame, picture: (id) => pictures[id] || "" };
})();
