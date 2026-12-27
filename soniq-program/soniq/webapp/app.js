// Soniq phone app. Polls the Soniq container for live state and shows a full-screen alert when Soniq finds a sound.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const ACTIVE = new Set(["homing", "starting", "learning", "listening", "heard", "following", "naming", "looking", "saving"]);
  const HOT = new Set(["heard", "following", "naming"]);
  const PHASE = {
    idle: ["Ready", ""],
    homing: ["Driving back", "Taking the rover back to its start spot for another take."],
    starting: ["Starting", "Getting the rover and its ears ready."],
    learning: ["Learning the room", "Listening to how quiet the room is first."],
    listening: ["Listening", "Waiting for anything louder than the room."],
    heard: ["Heard something", "Checking how steady the sound is before it moves."],
    following: ["Following the sound", ""],
    naming: ["Naming the sound", "Listening closely at the loudest spot."],
    looking: ["Looking", "Taking a picture and asking what is there."],
    saving: ["Writing the report", "Saving the picture and what it heard."],
    found: ["Found it", ""],
    quiet: ["Nothing heard", "Nothing got louder than the room this time."],
    stopped: ["Stopped", "Pick a sound in settings to go again."],
    error: ["Something went wrong", ""],
  };
  const SOUND_ICON = { slow_leak: "i-drop", burst_pipe: "i-drops", fire_alarm: "i-bell", crying_baby: "i-baby" };

  let s = null, online = false, seenRun = undefined, asked = null;
  let all = null; // every saved report, read when the history opens
  let lastFrame = null, busyPost = false, notice = null;
  let pushKey = null, pushOn = false, pushBusy = false, pushNote = "";
  let wantRun = new URLSearchParams(location.search).get("run"); // a tapped alert opens its own report

  const fmtTime = (t) => new Date(t).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const fmtDay = (t) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" }) + ", " + fmtTime(t);
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const shortSource = (t) => (t || "").split(/[;(]/)[0].trim();
  const signed = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1);
  const icon = (id) => `<svg class="ic"><use href="#${id}"/></svg>`;
  function iconFor(text, key) {
    if (key && SOUND_ICON[key]) return SOUND_ICON[key];
    const t = (text || "").toLowerCase();
    if (/smoke|alarm|beep|bleep|siren|buzzer/.test(t)) return "i-bell";
    if (/baby|cry|sob|whimper/.test(t)) return "i-baby";
    if (/drip|water|liquid|pour|splash|trickle|rain|fill|gurgl|stream/.test(t)) return "i-drop";
    return "i-ear";
  }
  const scoreOf = (heard, label) => { const h = (heard || []).find((x) => x.name === label) || (heard || [])[0]; return h ? h.score.toFixed(2) : ""; };
  const whenOf = (h) => h.when_ms || Date.parse(h.when);
  function setText(el, v) { if (el.textContent !== v) el.textContent = v; }

  // ---- render -----------------------------------------------------------------------------------------------
  function render() {
    const busy = s.busy || ACTIVE.has(s.phase);
    const latest = (s.history || [])[0];
    const rep = s.report;

    // header
    const pill = $("pill");
    pill.className = "pill" + (busy ? " on" : s.phase === "found" ? " found" : s.phase === "error" ? " err" : "");
    setText($("pilltx"), busy ? (s.phase === "listening" || s.phase === "learning" ? "Listening" : "Running")
      : s.phase === "found" ? "Found" : s.phase === "error" ? "Error" : s.phase === "stopped" ? "Stopped" : "Idle");
    const act = $("act");
    act.hidden = !busy;
    act.setAttribute("aria-busy", busyPost ? "true" : "false");
    $("seereport").hidden = !(s.phase === "found" && rep);
    $("tag").hidden = !(busy || rep) || !/synthetic/.test(s.audio_source || (rep && rep.audio_source) || "");

    // what's playing (settings): a tap switches that speaker on and Soniq goes
    const chips = $("chips");
    if (chips.childElementCount !== s.sounds.length) {
      chips.innerHTML = "";
      for (const x of s.sounds) {
        const b = document.createElement("button");
        b.type = "button"; b.setAttribute("role", "radio"); b.dataset.key = x.key;
        b.innerHTML = icon(SOUND_ICON[x.key] || "i-ear");
        b.append(x.label);
        b.title = x.kind;
        b.onclick = () => go(x.key);
        chips.append(b);
      }
    }
    if (asked && (Date.now() > asked.until || (busy && s.sound === asked.key))) asked = null;
    const on = asked ? asked.key : s.auto ? s.playing : busy ? s.sound : null;
    for (const b of chips.children) b.setAttribute("aria-checked", String(b.dataset.key === on));
    setText($("picknote"), s.mode === "offline"
      ? "Tap a sound to play it in the offline test home. Room acoustics are synthetic."
      : s.sim === "running" ? "Tap a sound to switch its speaker on in the sim. Soniq goes straight away."
      : "Tap a sound to switch its speaker on. Soniq goes as soon as the simulation runs.");

    // view
    const view = $("view"), img = $("frame"), chip = $("chip");
    if (s.frame_at) {
      if (lastFrame !== s.frame_at) {
        lastFrame = s.frame_at;
        const next = new Image();
        next.onload = () => { img.src = next.src; img.hidden = false; img.classList.remove("fade"); void img.offsetWidth; img.classList.add("fade"); };
        next.src = "/api/frame.jpg?t=" + s.frame_at;
      }
      view.classList.add("has-frame");
      chip.className = "chip " + (busy ? "live" : "");
      setText($("chiptx"), busy ? "Live · front camera" : "Last frame · " + fmtTime(s.frame_at * 1000));
    } else {
      img.hidden = true; view.classList.remove("has-frame");
      chip.className = "chip" + (busy ? " live" : "");
      setText($("chiptx"), s.mode === "offline"
        ? (busy ? "Listening · offline test home" : "Offline test home · no camera")
        : (busy ? "Listening · waiting for the camera" : "Waiting for the camera"));
    }
    const above = s.level_db != null && s.background_db != null ? s.level_db - s.background_db : null;
    const lv = above == null ? 0 : Math.max(0, Math.min(1, above / 60));
    const rings = $("rings");
    rings.style.setProperty("--lv", busy ? lv.toFixed(3) : "0");
    rings.classList.toggle("on", busy);
    rings.classList.toggle("hot", HOT.has(s.phase));
    $("meterfill").style.width = (busy ? lv * 100 : 0).toFixed(1) + "%";
    setText($("meterval"), busy && above != null ? signed(above) + " dB" : "Louder");

    renderDirection(busy);

    // what Soniq heard: this run, or the latest saved run while idle
    let name = "–", nameSub = "YAMNet", gain = "–", moved = "–", movedSub = "0 moves";
    const heard = (rep && rep.heard && rep.heard.length ? rep.heard : s.heard && s.heard.length ? s.heard : null);
    if (rep && rep.label) { name = rep.label; nameSub = "YAMNet " + scoreOf(heard, rep.label); }
    else if (heard) { name = heard[0].name; nameSub = "YAMNet " + heard[0].score.toFixed(2); }
    else if (busy && s.now_heard && s.now_heard.length) { name = s.now_heard[0].name; nameSub = "hearing now · " + s.now_heard[0].score.toFixed(2); }
    else if (s.heard_first && s.heard_first.length) { name = s.heard_first[0].name; nameSub = "first guess"; }
    if (s.best_db != null && s.first_db != null) gain = signed(s.best_db - s.first_db) + " dB";
    if (rep) gain = signed(rep.level_end_db - rep.level_start_db) + " dB";
    if (busy || rep || s.moves) { moved = (rep ? rep.metres : s.metres).toFixed(1) + " m"; movedSub = plural(rep ? rep.moves : s.moves, "move"); }
    if (!busy && !rep && s.phase !== "stopped" && latest) {
      name = latest.label || "Nothing heard"; nameSub = latest.heard[0] ? "YAMNet " + scoreOf(latest.heard, latest.label) : "last run";
      gain = signed(latest.gain_db) + " dB"; moved = Number(latest.metres).toFixed(1) + " m"; movedSub = plural(latest.moves, "move");
    }
    const mSound = $("m-sound");
    setText(mSound, name); mSound.className = name.length > 14 ? "small" : "";
    setText($("m-sound-sub"), nameSub); setText($("m-gain"), gain); setText($("m-moved"), moved); setText($("m-moved-sub"), movedSub);

    // status
    let [title, why] = PHASE[s.phase] || [s.phase, ""];
    if (s.phase === "idle") {
      why = !s.auto ? "Pick a sound in settings and Soniq goes."
        : s.sim === "loading" ? "The simulation is starting up."
        : s.sim !== "running" ? "Start the simulation in Cyberwave. Soniq goes by itself."
        : s.playing ? "Pick a sound in settings to go again."
        : "Waiting for a sound. Turn a speaker on, or pick one in settings.";
      if (asked) { title = "On it"; why = "Switching the speaker on."; }
    }
    if (s.phase === "listening" && s.background_db != null) why = `The room sits at ${s.background_db.toFixed(0)} dBFS. Waiting for anything clearly louder.`;
    if (s.phase === "heard" && s.heard_first && s.heard_first[0]) why = `First guess: ${s.heard_first[0].name}. Checking how steady it is before it moves.`;
    if (s.phase === "following") {
      why = s.bearing != null && (s.confidence || 0) >= 0.35
        ? `The 16-mic array hears it ${side(rel(s.bearing, s.heading || 0))}, so Soniq heads that way. ${s.metres.toFixed(1)} m so far.`
        : !s.moves ? "Working out which way the sound comes from."
        : `${plural(s.moves, "move")}, ${s.metres.toFixed(1)} m so far` + (s.best_db != null && s.first_db != null ? `, ${signed(s.best_db - s.first_db)} dB louder than where it started.` : ".");
    }
    if (s.phase === "found" && rep) why = `${rep.headline}. Stopped: ${rep.stopped_because}.`;
    if (s.phase === "error") why = s.error || "The run stopped with an error.";
    if (notice && Date.now() < notice.until && !busy) why = notice.text;
    if (!online) { title = "Can't reach Soniq"; why = "Check that the computer running Soniq is on and on the same Wi-Fi."; }
    setText($("state"), title);
    const reason = $("reason");
    setText(reason, why); reason.className = s.phase === "error" ? "bad" : "";
    setText($("when"), s.started_at ? (busy ? "Started " : "") + fmtTime((busy ? s.started_at : s.ended_at || s.started_at) * 1000) : "");

    // camera says
    const said = rep ? rep.camera : (!busy && latest ? latest.camera : null);
    const says = $("says");
    says.className = "says" + (said ? "" : " empty");
    setText($("saytx"), said ? `“${said}”` : busy ? "Soniq describes what it sees once it stops at the sound."
      : s.mode === "offline" ? "The offline test home has no camera, so there's nothing to describe." : "No description from the last run.");
    setText($("saywhen"), said && !rep && latest ? fmtDay(whenOf(latest)) : "");
    setText($("saynote"), said ? "From the picture taken where the sound was loudest." : "");

    renderThinking(busy);
    renderMap(busy);
    renderRuns();

    // footer
    setText($("source"), "Running on " + s.place + "." + (s.audio_source ? " Hearing: " + s.audio_source + "." : ""));
    const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
    const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
    $("install").hidden = !!standalone;
    setText($("install"), ios ? (pushKey && window.isSecureContext ? "For alerts on your lock screen: tap Share, then Add to Home Screen. Open Soniq from there and turn on alerts here." : "For full screen on iPhone: tap Share, then Add to Home Screen.") : "For full screen: open the browser menu and choose Add to Home screen.");
    setText($("resetnote"), s.mode === "cyberwave" ? "Stops, clears the screen and drives back to the start" : "Stops and clears the screen");
    if (pushKey && canPush) {
      $("alerts").hidden = false;
      $("alerts").disabled = pushBusy;
      setText($("alerts"), pushBusy ? "One moment" : pushOn ? "Turn off alerts" : "Turn on alerts");
    } else $("alerts").hidden = !("Notification" in window && window.isSecureContext && Notification.permission === "default");
    $("alertnote").hidden = !pushNote;
    setText($("alertnote"), pushNote);

    // a new finding pops up once
    if (wantRun) openAlert(wantRun);
    if (seenRun === undefined) {
      seenRun = s.run_id || (latest && latest.id) || null;
      // opened from a phone alert: some phones only open the start page, so show the finding it was about
      if (pushOn && s.phase === "found" && s.run_id && Date.now() / 1000 - s.ended_at < 600 && saved("soniq-shown") !== s.run_id) seenRun = null;
    }
    if (s.phase === "found" && s.run_id && s.run_id !== seenRun && rep) {
      seenRun = s.run_id; save("soniq-shown", s.run_id);
      const item = (s.history || []).find((h) => h.id === s.run_id);
      showFound({ rep, id: s.run_id, picture: item ? item.picture : false, fresh: true, sound: s.sound, when: Date.now() });
    }
  }

  // ---- direction (16-mic array) ------------------------------------------------------------------------------
  const rel = (b, h) => ((b - h + 540) % 360) - 180; // + = to the left of where the rover faces
  function side(r) { const a = Math.round(Math.abs(r)); return a <= 4 ? "straight ahead" : a >= 176 ? "behind" : `${a}° ${r > 0 ? "left" : "right"}`; }
  function renderDirection(busy) {
    const show = busy && s.bearing != null && ["following", "naming", "looking"].includes(s.phase);
    const dir = $("dir"), radar = $("radar");
    dir.hidden = !show; radar.hidden = !show;
    if (!show) return;
    const r = rel(s.bearing, s.heading || 0);
    const FOV = 62; // the front camera sees about 124 degrees across
    const mark = $("mark"), edge = $("edge");
    if (Math.abs(r) <= FOV) {
      mark.hidden = false; edge.hidden = true;
      mark.style.left = (50 - (r / FOV) * 46).toFixed(1) + "%";
      setText($("marktx"), "Sound " + (Math.abs(r) <= 4 ? "ahead" : side(r)));
    } else {
      mark.hidden = true; edge.hidden = false;
      edge.className = "edge " + (r > 0 ? "l" : "r");
      setText($("edgetx"), (r > 0 ? "◀ " : "") + "Sound " + side(r) + (r > 0 ? "" : " ▶"));
    }
    // radar: forward is up; power per 10 degrees, world bearings turned into the rover's frame
    const pw = s.power || [];
    if (pw.length) {
      const h = s.heading || 0;
      const pts = pw.map((v, i) => {
        const a = ((i * 360) / pw.length - h + 90) * Math.PI / 180; // forward (rel 0) points up
        const rr = 8 + 34 * Math.max(0, v);
        return `${(rr * Math.cos(a)).toFixed(1)},${(-rr * Math.sin(a)).toFixed(1)}`;
      });
      $("radarshape").setAttribute("d", "M" + pts.join("L") + "Z");
    }
    $("radarline").style.transform = `rotate(${(-r).toFixed(1)}deg)`;
  }

  function renderThinking(busy) {
    const steps = s.steps || [];
    const think = $("think");
    const has = steps.length > 0 && (busy || s.phase === "found" || s.phase === "stopped");
    think.hidden = !has;
    if (!has) return;
    setText($("thinkn"), `${plural(steps.length, "stop")}`);
    const list = $("steps");
    const key = steps.length + ":" + (steps[steps.length - 1] || {}).n;
    if (list.dataset.k === key) return;
    list.dataset.k = key;
    list.innerHTML = "";
    const recent = steps.slice(-5).reverse();
    recent.forEach((st, idx) => {
      const prev = steps[steps.length - 1 - idx - 1];
      const li = document.createElement("li");
      const k = document.createElement("span"); k.className = "k"; k.textContent = String(st.n).padStart(2, "0");
      const w = document.createElement("span"); w.className = "w";
      const r = rel(st.bearing, st.heading || 0);
      const sure = Math.round((st.confidence || 0) * 100);
      const louder = prev ? st.db - prev.db : 0;
      const what = sure >= 35 ? `Heard it ${side(r)}, ${sure}% sure` : `Direction unclear (${sure}%), checking which side is louder`;
      w.textContent = what;
      const sm = document.createElement("small");
      const lab = st.top && st.top[0] ? st.top[0].name : "";
      sm.textContent = (prev ? `${signed(louder)} dB since the last stop` : "first stop") + (lab ? ` · sounds like ${lab.toLowerCase()}` : "");
      w.append(sm);
      const d = document.createElement("span"); d.className = "d"; d.textContent = `${st.db.toFixed(1)} dB`;
      li.append(k, w, d);
      list.append(li);
    });
    setText($("thinknote"), "Direction comes from SRP-PHAT on the 16-mic array (120 mic pairs). "
      + (/synthetic/.test(s.audio_source || "") ? "The array signals in this setup are synthetic." : ""));
  }

  // ---- sound map: drawn only from Soniq's own stops (no floor plan) --------------------------------------------
  function soundMap(stops, est, heading, W = 340, H = 230) {
    stops = (stops || []).filter((p) => p.db != null && p.x != null);
    if (!stops.length) return "";
    const xs = stops.map((p) => p.x).concat(est ? [est.x] : []), ys = stops.map((p) => p.y).concat(est ? [est.y] : []);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const span = Math.max(2.4, x1 - x0 + 1.3, ((y1 - y0 + 1.3) * W) / H);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, k = W / span;
    const X = (x) => (W / 2 + (x - cx) * k).toFixed(1), Y = (y) => (H / 2 - (y - cy) * k).toFixed(1);
    const out = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Sound map: ${stops.length} stops">`];
    for (let g = Math.ceil(cx - span / 2); g <= cx + span / 2; g++) out.push(`<line class="g" x1="${X(g)}" y1="0" x2="${X(g)}" y2="${H}"/>`);
    const vspan = span * H / W;
    for (let g = Math.ceil(cy - vspan / 2); g <= cy + vspan / 2; g++) out.push(`<line class="g" x1="0" y1="${Y(g)}" x2="${W}" y2="${Y(g)}"/>`);
    out.push(`<polyline class="trk" points="${stops.map((p) => X(p.x) + "," + Y(p.y)).join(" ")}"/>`);
    const lo = Math.min(...stops.map((p) => p.db)), hi = Math.max(...stops.map((p) => p.db));
    for (const p of stops) {
      if (p.bearing == null) continue;
      const a = (p.bearing * Math.PI) / 180, L = 0.55;
      out.push(`<line class="ray" x1="${X(p.x)}" y1="${Y(p.y)}" x2="${X(p.x + L * Math.cos(a))}" y2="${Y(p.y + L * Math.sin(a))}" opacity="${(0.25 + 0.65 * (p.confidence || 0)).toFixed(2)}"/>`);
    }
    if (est) {
      const r = Math.max(9, Math.min(40, est.spread_m * k * 1.5));
      out.push(`<circle class="est" cx="${X(est.x)}" cy="${Y(est.y)}" r="${r.toFixed(1)}"/><circle class="estd" cx="${X(est.x)}" cy="${Y(est.y)}" r="3"/>`);
      const right = Number(X(est.x)) < W - 110;
      out.push(`<text class="e" x="${(Number(X(est.x)) + (right ? r + 6 : -r - 6)).toFixed(1)}" y="${(Number(Y(est.y)) + 4).toFixed(1)}" text-anchor="${right ? "start" : "end"}">Directions cross here</text>`);
    }
    stops.forEach((p, i) => {
      const t = hi > lo ? (p.db - lo) / (hi - lo) : 1;
      if (i === stops.length - 1) return;
      out.push(`<circle class="st" cx="${X(p.x)}" cy="${Y(p.y)}" r="${(3 + 3 * t).toFixed(1)}" opacity="${(0.25 + 0.75 * t).toFixed(2)}"/>`);
    });
    const last = stops[stops.length - 1];
    const prev = stops[stops.length - 2];
    const h = heading != null ? (heading * Math.PI) / 180 : prev ? Math.atan2(last.y - prev.y, last.x - prev.x) : 0;
    out.push(`<line class="rovh" x1="${X(last.x)}" y1="${Y(last.y)}" x2="${X(last.x + 0.28 * Math.cos(h))}" y2="${Y(last.y + 0.28 * Math.sin(h))}"/><circle class="rov" cx="${X(last.x)}" cy="${Y(last.y)}" r="6.5"/>`);
    out.push(`<line class="sb" x1="14" y1="${H - 14}" x2="${(14 + k).toFixed(1)}" y2="${H - 14}"/><text x="${(18 + k).toFixed(1)}" y="${H - 10}">1 m</text>`);
    out.push("</svg>");
    return out.join("");
  }

  function renderMap(busy) {
    const live = s.steps && s.steps.length ? s.steps : null;
    const fromRep = !live && s.report && s.report.track ? s.report.track.filter((t) => t.kind !== "via") : null;
    const stops = live || fromRep;
    const show = !!(stops && stops.length && (busy || s.phase === "found" || s.phase === "stopped"));
    $("smap").hidden = !show;
    if (!show) return;
    const est = (s.report && s.report.estimate) || s.estimate;
    const key = stops.length + ":" + JSON.stringify(est) + ":" + (s.heading || 0);
    const box = $("mapbox");
    if (box.dataset.k !== key) { box.dataset.k = key; box.innerHTML = soundMap(stops, est, s.heading); }
    setText($("smapn"), est ? `${plural(est.used, "direction")} agree within ${est.spread_m.toFixed(2)} m` : plural(stops.length, "stop"));
  }

  function renderRuns() {
    const list = $("list"), hist = all && all.length >= (s.history || []).length ? all : s.history || [];
    const key = hist.map((h) => h.id + h.picture).join("|");
    setText($("runcount"), hist.length ? plural(hist.length, "report") + " · tap one to open it" : "");
    if (list.dataset.k === key) return;
    list.dataset.k = key;
    list.innerHTML = "";
    if (!hist.length) {
      const p = document.createElement("p"); p.className = "emptyruns";
      p.textContent = "No runs yet. Your first one shows up here.";
      list.append(p); return;
    }
    for (const h of hist) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "run";
      const th = document.createElement("span"); th.className = "thumb";
      if (h.picture) { const im = document.createElement("img"); im.loading = "lazy"; im.alt = ""; im.src = `/runs/${h.id}.jpg`; th.append(im); }
      else th.innerHTML = icon(iconFor(h.label, h.sound));
      const tx = document.createElement("span"); tx.className = "tx";
      const t1 = document.createElement("span"); t1.className = "t1";
      const dot = document.createElement("i"); if (!h.label) dot.className = "q";
      t1.append(dot, h.label || "Nothing heard");
      const t2 = document.createElement("span"); t2.className = "t2"; t2.textContent = fmtDay(whenOf(h));
      const t3 = document.createElement("span"); t3.className = "t3 num";
      t3.textContent = `${signed(h.gain_db)} dB · ${Number(h.metres).toFixed(1)} m · ${plural(h.moves, "move")}` + (h.synthetic ? " · synthetic hearing" : "");
      tx.append(t1, t2, t3);
      if (h.stopped_because) {
        const t4 = document.createElement("span"); t4.className = "t2 why";
        t4.textContent = "Stopped: " + h.stopped_because; tx.append(t4);
      }
      b.append(th, tx);
      b.insertAdjacentHTML("beforeend", icon("i-chev"));
      b.onclick = () => openRun(h);
      list.append(b);
    }
  }

  async function openRun(h) {
    try {
      const r = await fetch(`/runs/${h.id}.json`);
      const rep = await r.json();
      showFound({ rep, id: h.id, picture: h.picture, fresh: false, sound: h.sound, when: whenOf(h) });
    } catch (e) { /* stays closed */ }
  }

  // ---- alerts on the lock screen (soniq/push.py), only when Soniq was started with them ----------------------------
  const saved = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const save = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private window */ } };
  const canPush = window.isSecureContext && location.protocol === "https:" && "serviceWorker" in navigator && "PushManager" in window && "Notification" in window;
  const bytes = (b) => Uint8Array.from(atob(b.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
  const post = async (path, body) => (await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();

  async function openAlert(id) {
    wantRun = null;
    const u = new URL(location.href);
    if (u.searchParams.has("run")) { u.searchParams.delete("run"); history.replaceState(null, "", u.pathname + u.search); }
    if (!/^[0-9]{8}-[0-9]{6}-[a-z_]+$/.test(id)) return;
    seenRun = id; save("soniq-shown", id);
    try {
      const r = await fetch(`/runs/${id}.json`);
      if (!r.ok) return;
      const rep = await r.json(), h = (s.history || []).find((x) => x.id === id);
      const when = h ? whenOf(h) : Date.now();
      openMenu(false); $("histsheet").hidden = true;
      showFound({ rep, id, picture: !!(h && h.picture), fresh: Date.now() - when < 600000, sound: id.slice(16), when });
    } catch (e) { /* the start page is still there */ }
  }

  async function setUpPush() {
    try {
      const r = await fetch("/api/push", { cache: "no-store" });
      if (!r.ok) return;
      pushKey = (await r.json()).key;
      if (!canPush) return;
      const sub = await (await navigator.serviceWorker.ready).pushManager.getSubscription();
      if (!sub || Notification.permission !== "granted") return;
      if (!sameKey(sub)) { await sub.unsubscribe(); return; }
      pushOn = true;
      await post("/api/push", { subscription: sub.toJSON(), origin: location.origin, again: true });
    } catch (e) { /* stays as it was */ } finally { if (s) render(); }
  }
  function sameKey(sub) {
    const a = sub.options && sub.options.applicationServerKey;
    return !a || String(new Uint8Array(a)) === String(bytes(pushKey));
  }

  async function switchPush() {
    pushNote = "";
    try {
      if (pushOn) {
        const sub = await (await navigator.serviceWorker.ready).pushManager.getSubscription();
        pushOn = false;
        if (sub) { await post("/api/push/off", { endpoint: sub.endpoint }); await sub.unsubscribe(); }
        pushNote = "Alerts are off.";
        return;
      }
      const ok = await Notification.requestPermission(); // straight from the tap, or the phone won't ask
      if (ok !== "granted") { pushNote = "Alerts are blocked for Soniq. You can allow them in this phone's settings, under Notifications."; return; }
      pushBusy = true; render();
      const pm = (await navigator.serviceWorker.ready).pushManager;
      const old = await pm.getSubscription();
      if (old && !sameKey(old)) await old.unsubscribe();
      const sub = await pm.subscribe({ userVisibleOnly: true, applicationServerKey: bytes(pushKey) });
      const j = await post("/api/push", { subscription: sub.toJSON(), origin: location.origin });
      pushOn = true;
      pushNote = j.ok ? "Alerts are on. One should show up now to say so." : j.message;
    } catch (e) { pushNote = "Couldn't turn alerts on: " + (e.message || e.name); }
    finally { pushBusy = false; if (s) render(); }
  }

  // ---- the alert sheet ----------------------------------------------------------------------------------------
  function showFound({ rep, id, picture, fresh, sound, when }) {
    const sheet = $("found");
    const label = rep.label || (rep.heard && rep.heard[0] && rep.heard[0].name) || "A sound";
    $("f-icon").innerHTML = icon(iconFor(label, sound));
    setText($("f-eyebrow"), fresh ? "Soniq found it" : "Earlier run · " + fmtDay(when));
    setText($("f-title"), label);
    const others = (rep.heard || []).filter((h) => h.name !== label).slice(0, 2).map((h) => h.name);
    setText($("f-also"), others.length ? "Also sounds like " + others.join(", ").toLowerCase() : "");
    $("f-fig").hidden = !picture;
    const stops = (rep.track || []).filter((t) => t.kind !== "via" && t.bearing != null);
    const fm = $("f-map");
    fm.hidden = !stops.length;
    fm.innerHTML = stops.length ? soundMap(stops, rep.estimate, null, 340, 200) : "";
    if (picture) $("f-img").src = `/runs/${id}.jpg`;
    setText($("f-say"), rep.camera ? `“${rep.camera}”` : "");
    const facts = $("f-facts"); facts.innerHTML = "";
    const add = (k, v) => { const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd"); dd.textContent = v; facts.append(dt, dd); };
    if (rep.heard && rep.heard[0]) add("YAMNet", `${label} · ${scoreOf(rep.heard, label)}`);
    add("Got louder", `${signed(rep.level_end_db - rep.level_start_db)} dB`);
    add("Went", `${Number(rep.metres).toFixed(1)} m in ${plural(rep.moves, "move")}`);
    add("Took", `${Math.round(rep.seconds)} s`);
    add("Stopped", rep.stopped_because || "–");
    const synth = /synthetic/.test(rep.audio_source || "");
    setText($("f-note"), (rep.camera ? "" : picture ? "No camera description this run. " : "No camera in this setup. ")
      + (synth ? "Hearing in this run is synthetic: " : "Hearing: ") + shortSource(rep.audio_source) + ".");
    sheet.querySelector(".flash").hidden = !fresh;
    sheet.hidden = false;
    $("f-ok").focus({ preventScroll: true });
    if (fresh) {
      if (navigator.vibrate) navigator.vibrate([400, 150, 400, 150, 800]);
      notify(label, rep.camera || `${signed(rep.level_end_db - rep.level_start_db)} dB louder where it stopped.`);
    }
  }
  $("f-ok").onclick = () => { $("found").hidden = true; };
  $("found").addEventListener("click", (e) => { if (e.target.id === "found") $("found").hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key !== "Escape") return; if (!$("found").hidden) $("found").hidden = true; else if (!$("histsheet").hidden) openHist(false); else if (!$("menu").hidden) openMenu(false); });

  async function notify(title, body) {
    if (pushOn) return; // Soniq sends this phone its own
    if (!("Notification" in window) || Notification.permission !== "granted" || document.visibilityState === "visible" && document.hasFocus()) return;
    const opts = { body, icon: "/icons/icon-192.png", badge: "/icons/icon-192.png", tag: "soniq", renotify: true, vibrate: [400, 150, 400, 150, 800] };
    try { const reg = await navigator.serviceWorker.ready; reg.showNotification("Soniq heard: " + title, opts); }
    catch (e) { try { new Notification("Soniq heard: " + title, opts); } catch (e2) { /* not allowed here */ } }
  }
  $("checkbtn").onclick = async () => {
    const ul = $("checks"); ul.hidden = false; ul.innerHTML = "<li><i>…</i><span>Checking Cyberwave…</span></li>";
    try {
      const j = await (await fetch("/api/check", { cache: "no-store" })).json();
      ul.innerHTML = "";
      for (const r of j.rows || []) {
        const li = document.createElement("li"); li.className = r.ok ? "ok" : "bad";
        const i = document.createElement("i"); i.textContent = r.ok ? "✓" : "!";
        const t = document.createElement("span"); t.textContent = `${r.name}: ${r.detail}`;
        if (r.fix) { const sm = document.createElement("small"); sm.textContent = r.fix; t.append(sm); }
        li.append(i, t); ul.append(li);
      }
    } catch (e) { ul.innerHTML = "<li class='bad'><i>!</i><span>Can't reach Soniq.</span></li>"; }
  };
  $("alerts").onclick = async () => { if (pushKey && canPush) return switchPush(); try { await Notification.requestPermission(); } finally { if (s) render(); } };

  // ---- actions ----------------------------------------------------------------------------------------------
  async function send(path, body) {
    if (!s || busyPost) return;
    busyPost = true; render();
    try {
      const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
      const j = await r.json();
      notice = !j.ok && j.message ? { text: j.message, until: Date.now() + 6000 } : null;
    } catch (e) { online = false; }
    busyPost = false;
    poll(true);
  }
  const go = (key) => { asked = { key, until: Date.now() + 12000 }; $("found").hidden = true; openMenu(false); send("/api/pick", { sound: key }); };
  $("act").onclick = () => send("/api/stop");
  $("reset").onclick = () => {
    asked = null; lastFrame = null; $("found").hidden = true;
    openMenu(false); send("/api/reset");
  };
  $("seereport").onclick = () => {
    if (!s || !s.report) return;
    const item = (s.history || []).find((h) => h.id === s.run_id);
    showFound({ rep: s.report, id: s.run_id, picture: item ? item.picture : false, fresh: false, sound: s.sound, when: item ? whenOf(item) : Date.now() });
  };

  async function openHist(open) {
    $("histsheet").hidden = !open;
    $("hist").setAttribute("aria-expanded", String(open));
    (open ? $("histx") : $("hist")).focus({ preventScroll: true });
    if (!open) return;
    try { all = await (await fetch("/api/history", { cache: "no-store" })).json(); if (s) renderRuns(); } catch (e) { /* keeps the recent ones */ }
  }
  $("hist").onclick = () => openHist(true);
  $("histx").onclick = () => openHist(false);
  $("histsheet").addEventListener("click", (e) => { if (e.target.id === "histsheet") openHist(false); });

  function openMenu(open) {
    $("menu").hidden = !open;
    $("gear").setAttribute("aria-expanded", String(open));
    (open ? $("menux") : $("gear")).focus({ preventScroll: true });
  }
  $("gear").onclick = () => openMenu(true);
  $("menux").onclick = () => openMenu(false);
  $("menu").addEventListener("click", (e) => { if (e.target.id === "menu") openMenu(false); });

  // ---- polling ----------------------------------------------------------------------------------------------
  let timer = null;
  async function poll(now) {
    clearTimeout(timer);
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      s = await r.json(); online = true;
    } catch (e) { online = false; }
    if (s) render();
    else { setText($("state"), "Can't reach Soniq"); setText($("reason"), "Check that the computer running Soniq is on and on the same Wi-Fi."); }
    const fast = s && (s.busy || ACTIVE.has(s.phase));
    timer = setTimeout(poll, document.hidden ? 5000 : fast ? 800 : 2500);
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(true); });

  if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("/sw.js").catch(() => {});
  if ("serviceWorker" in navigator) navigator.serviceWorker.addEventListener("message", (e) => { if (e.data && e.data.run) { wantRun = String(e.data.run); if (s) render(); } });
  // know first whether this phone gets alerts, but never wait long for it
  Promise.race([setUpPush(), new Promise((r) => setTimeout(r, 1500))]).then(() => poll(true));
})();
