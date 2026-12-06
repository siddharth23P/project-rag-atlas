(function () {
  "use strict";

  const state = {
    apiBase: "",
    sessionId: null,
    phase: "boot",
    chapterIndex: 0,
    quizMode: "diagnostic", // diagnostic | test
    question: null,
    chapter: null,
    testQuestions: [],
    mindMap: null,
    activePair: null,
    lastView: "boot",
    sessionStartedAt: null,
    firstAnswerSent: false,
    chapterEnteredAt: null,
    testAttempt: 0,
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg) {
    const el = $("toast");
    el.hidden = false;
    el.textContent = msg;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => {
      el.hidden = true;
    }, 2800);
  }

  function setChips() {
    $("phaseChip").textContent = (state.phase || "BOOT").toUpperCase();
    $("phaseChip").className =
      "chip " + (state.phase === "diagnostic" || state.phase === "ready" ? "chip-warn" : "");
    $("chapterChip").textContent = `CH ${state.chapterIndex ?? "—"}`;
    const pair = state.activePair;
    const gate = pair && pair.gate_pct != null ? `${pair.gate_pct}%` : "";
    $("sessionChip").textContent = state.sessionId
      ? `${state.sessionId.slice(0, 8)}${gate ? " · g" + gate : ""}`
      : "no session";
  }

  function rememberPair(data) {
    if (data && data.active_pair) state.activePair = data.active_pair;
  }

  function showView(name) {
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("view-active"));
    const el = document.querySelector(`[data-view="${name}"]`);
    if (el) el.classList.add("view-active");
    state.lastView = name;
    setChips();
    track("surface_view", { surface: name });
  }

  /** Fire-and-forget UX metric (parallel self-improve loop). */
  function track(event, extra = {}) {
    const payload = {
      event,
      session_id: state.sessionId,
      surface: extra.surface || state.lastView || null,
      backend_path: extra.backend_path || null,
      value: extra.value != null ? extra.value : null,
      props: extra.props || {},
    };
    const base = (state.apiBase || "").replace(/\/$/, "");
    fetch(`${base}/ux/events`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive: true,
    }).catch(() => {});
  }

  async function api(path, opts = {}) {
    const base = (state.apiBase || "").replace(/\/$/, "");
    const url = `${base}${path}`;
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error(data.detail || res.statusText || "request failed");
    }
    return data;
  }

  function renderQuiz() {
    const q = state.question;
    if (!q) return;
    $("quizEyebrow").textContent =
      state.quizMode === "diagnostic"
        ? "DIAGNOSTIC · NO HINTS · REASONING WEIGHTED"
        : `CHAPTER ${state.chapterIndex} TEST · NO HINTS`;
    $("quizPrompt").textContent = q.prompt || "";
    $("quizMeta").textContent = `Q ${(q.index ?? 0) + 1}/${q.total ?? "?"} · ${q.topic || ""}`;
    $("quizAnswer").value = "";
    $("quizScore").hidden = true;
    showView("quiz");
    $("quizPrompt").classList.remove("reveal-rise");
    void $("quizPrompt").offsetWidth;
    $("quizPrompt").classList.add("reveal-rise");
  }

  function renderDeferred(items) {
    const panel = $("deferredPanel");
    const list = $("deferredList");
    list.innerHTML = "";
    if (!items || !items.length) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    items.forEach((item) => {
      const div = document.createElement("div");
      div.className = "deferred-item";
      div.innerHTML = `<strong>${item.topic || "topic"}</strong> · from ch ${item.source_chapter}<br/>${item.coaching || ""}`;
      list.appendChild(div);
    });
  }

  function renderDemos(demos) {
    const tabs = $("demoTabs");
    const stage = $("demoStage");
    tabs.innerHTML = "";
    stage.innerHTML = "";
    if (!demos || !demos.length) {
      stage.textContent = "No demos attached — MCP can register more.";
      return;
    }
    demos.forEach((demo, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "demo-tab" + (i === 0 ? " active" : "");
      btn.textContent = demo.title || demo.engine;
      btn.addEventListener("click", () => {
        tabs.querySelectorAll(".demo-tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        window.AtlasDemos.mountDemo(stage, demo);
        track("demo_engage", {
          surface: "demo_lab",
          props: { engine: demo.engine || demo.title || "demo" },
        });
      });
      tabs.appendChild(btn);
    });
    window.AtlasDemos.mountDemo(stage, demos[0]);
    track("demo_engage", {
      surface: "demo_lab",
      props: { engine: demos[0].engine || demos[0].title || "demo", auto: true },
    });
  }

  function renderChapter(ch) {
    state.chapter = ch;
    state.chapterIndex = ch.chapter_index ?? state.chapterIndex;
    state.mindMap = ch.mind_map || state.mindMap;
    $("chapterEyebrow").textContent = `CHAPTER ${ch.chapter_index}`;
    $("chapterTitle").textContent = ch.title || "Chapter";
    const ol = $("topicList");
    ol.innerHTML = "";
    (ch.sections || []).forEach((s, i) => {
      const li = document.createElement("li");
      li.textContent = s.title || s.topic;
      if (i === 0) li.classList.add("active");
      li.addEventListener("click", () => {
        ol.querySelectorAll("li").forEach((x) => x.classList.remove("active"));
        li.classList.add("active");
        paintSection(s);
      });
      ol.appendChild(li);
    });
    if (ch.sections && ch.sections[0]) paintSection(ch.sections[0]);
    renderDeferred(ch.deferred_coaching || []);
    renderDemos(ch.demos || []);
    $("advanceBtn").hidden = true;
    $("toTestBtn").hidden = !(ch.test_questions && ch.test_questions.length);
    state.testQuestions = ch.test_questions || [];
    state.chapterEnteredAt = performance.now();
    showView("chapter");
  }

  function paintSection(s) {
    const el = $("sectionReader");
    el.innerHTML = "";
    const h = document.createElement("h3");
    h.textContent = s.title || s.topic;
    const p = document.createElement("p");
    p.textContent = s.content || "";
    el.appendChild(h);
    el.appendChild(p);
  }

  function renderResults(data) {
    $("resultsTitle").textContent = "Scores locked — coaching waits for N+2.";
    const defer = data.coaching_deferred_to_chapter;
    $("resultsSub").textContent = defer
      ? `Misses queued for chapter ${defer}. Pass ${data.passed_count}/${data.total}.`
      : `Pass ${data.passed_count}/${data.total}. No deferred coaching queued.`;
    const ul = $("resultsList");
    ul.innerHTML = "";
    (data.results || []).forEach((r) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${r.topic}</span><span>${r.passed ? "PASS" : "MISS"} · u=${Number(r.understanding).toFixed(2)}</span>`;
      ul.appendChild(li);
    });
    rememberPair(data);
    const pair = data.active_pair || state.activePair;
    const gateLine = $("pairGateLine");
    if (pair && pair.papers) {
      gateLine.textContent = pair.papers
        .map(
          (p) =>
            `${p.title || p.doc_id}: ${Number(p.mastery_pct || 0).toFixed(0)}% / gate ${pair.gate_pct}%`
        )
        .join(" · ");
    } else {
      gateLine.textContent = "";
    }
    const cleared = data.pair_gate && data.pair_gate.pair_cleared;
    $("resultsAdvance").hidden = !!cleared;
    $("resultsNextPair").hidden = !cleared;
    state.mindMap = data.mind_map || state.mindMap;
    showView("results");
  }

  function drawMindGraph(graph) {
    const host = $("mindNodes");
    host.innerHTML = "";
    const canvas = document.createElement("canvas");
    canvas.id = "mindCanvas";
    host.appendChild(canvas);
    const legend = document.createElement("div");
    legend.className = "edge-legend";
    legend.innerHTML =
      '<span class="leg-prereq">prereq</span><span class="leg-related">related</span><span class="leg-mastery">mastery</span>';
    host.appendChild(legend);

    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    // Circular layout with mastery-weighted radius jitter.
    const cx = W / 2;
    const cy = H / 2;
    const R = Math.min(W, H) * 0.34;
    const pos = {};
    nodes.forEach((n, i) => {
      const ang = (i / Math.max(nodes.length, 1)) * Math.PI * 2 - Math.PI / 2;
      const m = Number(n.mastery ?? n.understanding ?? 0);
      const rad = R * (0.75 + 0.35 * (1 - m));
      pos[n.id] = { x: cx + Math.cos(ang) * rad, y: cy + Math.sin(ang) * rad, n };
    });

    let t0 = performance.now();
    function frame(now) {
      const pulse = 0.5 + 0.5 * Math.sin((now - t0) / 280);
      ctx.clearRect(0, 0, W, H);

      edges.forEach((e) => {
        const a = pos[e.source];
        const b = pos[e.target];
        if (!a || !b) return;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        const color =
          e.rel === "prereq" ? "#ff2d55" : e.rel === "mastery" ? "#c8ff00" : "#00e8ff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5 + (e.weight || 0.5) * 2;
        ctx.setLineDash(e.rel === "related" ? [6, 4] : []);
        ctx.lineDashOffset = e.rel === "related" ? -((now / 30) % 24) : 0;
        ctx.globalAlpha = 0.55 + 0.35 * pulse * (e.rel === "prereq" ? 1 : 0.4);
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.setLineDash([]);
        // arrow
        const ang = Math.atan2(b.y - a.y, b.x - a.x);
        const ax = b.x - Math.cos(ang) * 16;
        const ay = b.y - Math.sin(ang) * 16;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - 8 * Math.cos(ang - 0.4), ay - 8 * Math.sin(ang - 0.4));
        ctx.lineTo(ax - 8 * Math.cos(ang + 0.4), ay - 8 * Math.sin(ang + 0.4));
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.fill();
      });

      nodes.forEach((n) => {
        const p = pos[n.id];
        if (!p) return;
        const m = Number(n.mastery ?? n.understanding ?? 0);
        const r = 14 + m * 16;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + pulse * (n.status === "gap" ? 3 : 1), 0, Math.PI * 2);
        ctx.fillStyle =
          n.status === "gap" ? "#ff2d55" : n.status === "learning" ? "#ffb703" : "#c8ff00";
        ctx.globalAlpha = 0.9;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#050508";
        ctx.stroke();
        ctx.fillStyle = "#0a0a0c";
        ctx.font = "600 11px IBM Plex Mono, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const label = (n.label || "").slice(0, 14);
        ctx.fillText(label, p.x, p.y);
      });

      if (document.getElementById("view-mind")?.classList.contains("view-active")) {
        requestAnimationFrame(frame);
      }
    }
    requestAnimationFrame(frame);
  }

  async function loadMind() {
    if (!state.sessionId) return;
    const data = await api(`/tutor/mind-map?session_id=${encodeURIComponent(state.sessionId)}`);
    state.mindMap = data.mind_map;
    showView("mind");
    requestAnimationFrame(() => drawMindGraph(state.mindMap));
  }

  // --- events ---

  $("bootForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    $("bootError").hidden = true;
    state.apiBase = $("apiBaseInput").value.trim();
    try {
      const data = await api("/tutor/start", {
        method: "POST",
        body: JSON.stringify({ n_questions: 6 }),
      });
      state.sessionId = data.session_id;
      state.phase = data.phase;
      state.chapterIndex = data.chapter_index ?? 0;
      state.quizMode = "diagnostic";
      state.question = data.question;
      state.mindMap = data.mind_map || null;
      rememberPair(data);
      state.sessionStartedAt = performance.now();
      state.firstAnswerSent = false;
      state.testAttempt = 0;
      track("session_start", {
        surface: "boot",
        backend_path: "/tutor/start",
      });
      renderQuiz();
      const titles = (data.active_pair && data.active_pair.papers || [])
        .map((p) => p.title || p.doc_id)
        .join(" · ");
      toast(titles ? `Pair: ${titles}` : "Diagnostic started — no hints.");
    } catch (err) {
      $("bootError").hidden = false;
      $("bootError").textContent = String(err.message || err);
    }
  });

  $("toTestBtn").addEventListener("click", () => {
    if (!state.testQuestions.length) return;
    state.quizMode = "test";
    state._testIdx = 0;
    state._testAnswers = [];
    state.testAttempt += 1;
    if (state.testAttempt > 1) {
      track("test_retry", {
        surface: "test",
        backend_path: "/tutor/test",
        value: state.testAttempt,
      });
    }
    state.question = state.testQuestions[0];
    renderQuiz();
  });

  $("quizForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const answer = $("quizAnswer").value;
    try {
      if (!state.firstAnswerSent && state.sessionStartedAt != null) {
        track("first_answer", {
          surface: state.quizMode === "test" ? "test" : "diagnostic",
          backend_path:
            state.quizMode === "test" ? "/tutor/test" : "/tutor/diagnostic/answer",
          value: Math.round(performance.now() - state.sessionStartedAt),
        });
        state.firstAnswerSent = true;
      }
      if (state.quizMode === "test") {
        const q = state.question;
        state._testAnswers.push({ question_id: q.question_id, answer });
        state._testIdx += 1;
        if (state._testIdx < state.testQuestions.length) {
          state.question = state.testQuestions[state._testIdx];
          $("quizScore").hidden = false;
          $("quizScore").textContent = `Locked ${state._testIdx}/${state.testQuestions.length} — no coaching yet.`;
          setTimeout(renderQuiz, 350);
          return;
        }
        const data = await api("/tutor/test", {
          method: "POST",
          body: JSON.stringify({
            session_id: state.sessionId,
            answers: state._testAnswers,
            explain: false,
          }),
        });
        state.phase = data.phase;
        track("session_complete", {
          surface: "results",
          backend_path: "/tutor/test",
          props: {
            passed_count: data.passed_count,
            total: data.total,
          },
        });
        renderResults(data);
        return;
      }

      const data = await api("/tutor/diagnostic/answer", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, answer }),
      });
      state.phase = data.phase;
      state.chapterIndex = data.chapter_index ?? state.chapterIndex;
      rememberPair(data);
      const sc = data.scored || {};
      $("quizScore").hidden = false;
      $("quizScore").textContent = `${sc.passed ? "PASS signal" : "MISS signal"} · understanding ${Number(sc.understanding || 0).toFixed(2)} (coaching deferred)`;
      if (data.done) {
        toast("Diagnostic done — loading chapter…");
        state.mindMap = data.mind_map;
        const ch = await api(`/tutor/chapter?session_id=${encodeURIComponent(state.sessionId)}`);
        rememberPair(ch);
        renderChapter(ch);
      } else {
        state.question = data.question;
        setTimeout(renderQuiz, 450);
      }
    } catch (err) {
      toast(String(err.message || err));
    }
  });

  $("resultsAdvance").addEventListener("click", async () => {
    try {
      await api("/tutor/advance", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId }),
      });
      const ch = await api(`/tutor/chapter?session_id=${encodeURIComponent(state.sessionId)}`);
      state.phase = ch.phase;
      rememberPair(ch);
      renderChapter(ch);
      toast(`Chapter ${ch.chapter_index} — check deferred coaching.`);
    } catch (err) {
      toast(String(err.message || err));
    }
  });

  $("resultsNextPair").addEventListener("click", async () => {
    try {
      const data = await api("/tutor/advance-pair", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, n_questions: 6 }),
      });
      state.sessionId = data.session_id;
      state.phase = data.phase;
      state.chapterIndex = data.chapter_index ?? 0;
      state.quizMode = "diagnostic";
      state.question = data.question;
      state.mindMap = data.mind_map || state.mindMap;
      rememberPair(data);
      renderQuiz();
      toast("New paper pair — diagnostic (no hints).");
    } catch (err) {
      toast(String(err.message || err));
    }
  });

  $("resultsMind").addEventListener("click", () => {
    loadMind().catch((e) => toast(String(e.message || e)));
  });
  $("mindBack").addEventListener("click", () => {
    if (state.chapter) showView("chapter");
    else showView("results");
  });
  $("advanceBtn").addEventListener("click", () => $("resultsAdvance").click());

  document.querySelectorAll("[data-nav='boot']").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      if (state.sessionId && state.phase === "chapter" && state.chapterEnteredAt != null) {
        track("chapter_abandon", {
          surface: "chapter",
          backend_path: "/tutor/chapter",
          props: { chapter_index: state.chapterIndex },
        });
      }
      showView("boot");
    });
  });

  $("ratingForm").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const v = $("ratingSelect").value;
    if (!v) {
      toast("Pick a rating first.");
      return;
    }
    track("rating", { surface: "results", value: Number(v) });
    toast("Rating recorded — thanks.");
  });

  // Heuristic abandon: leaving the tab mid-chapter.
  document.addEventListener("visibilitychange", () => {
    if (
      document.visibilityState === "hidden" &&
      state.sessionId &&
      state.lastView === "chapter" &&
      state.chapterEnteredAt != null
    ) {
      track("chapter_abandon", {
        surface: "chapter",
        backend_path: "/tutor/chapter",
        props: { chapter_index: state.chapterIndex, reason: "visibility" },
      });
    }
  });

  setChips();
  showView("boot");
})();
