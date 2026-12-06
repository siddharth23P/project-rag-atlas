/* Live algorithm lab engines — params → impact metrics + viz. */
(function (global) {
  "use strict";

  function softmax(logits, temperature) {
    const t = Math.max(0.05, temperature);
    const scaled = logits.map((x) => x / t);
    const m = Math.max(...scaled);
    const exps = scaled.map((x) => Math.exp(x - m));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  function entropy(probs) {
    return -probs.reduce((acc, p) => (p > 1e-12 ? acc + p * Math.log2(p) : acc), 0);
  }

  function engines() {
    return {
      softmax_temperature: {
        run(params) {
          const n = 8;
          const spread = Number(params.logit_spread) || 2.5;
          const logits = Array.from({ length: n }, (_, i) => {
            const center = (n - 1) / 2;
            return spread * (1 - Math.abs(i - center) / center) + (i % 3) * 0.15;
          });
          const probs = softmax(logits, Number(params.temperature) || 1);
          const maxProb = Math.max(...probs);
          const H = entropy(probs);
          const eff = Math.pow(2, H);
          return {
            metrics: {
              entropy: H.toFixed(3),
              max_prob: maxProb.toFixed(3),
              effective_n: eff.toFixed(2),
            },
            viz: { type: "bars", values: probs },
          };
        },
      },
      scaled_dot_product: {
        run(params) {
          const dk = Math.max(1, Number(params.d_k) || 64);
          const raw = Number(params.raw_dot) || 12;
          const unscaled = Array.from({ length: 6 }, (_, i) => raw * (1 - i * 0.12));
          const scaled = unscaled.map((x) => x / Math.sqrt(dk));
          const pUn = softmax(unscaled, 1);
          const pSc = softmax(scaled, 1);
          const peakRatio = Math.max(...pUn) / Math.max(1e-9, Math.max(...pSc));
          return {
            metrics: {
              unscaled_max: Math.max(...pUn).toFixed(3),
              scaled_max: Math.max(...pSc).toFixed(3),
              peak_ratio: peakRatio.toFixed(2),
            },
            viz: {
              type: "heatmap",
              rows: [pUn, pSc],
              rowLabels: ["unscaled", "scaled"],
            },
          };
        },
      },
      rrf_fusion: {
        run(params) {
          const k = Math.max(1, Number(params.rrf_k) || 60);
          const dw = Number(params.dense_weight) || 1;
          const lw = Number(params.lex_weight) || 1;
          const docs = ["A", "B", "C", "D", "E", "F"];
          const denseRank = [0, 2, 1, 4, 3, 5];
          const lexRank = [3, 0, 4, 1, 5, 2];
          const scores = docs.map((id, i) => {
            const s =
              dw * (1 / (k + denseRank[i] + 1)) + lw * (1 / (k + lexRank[i] + 1));
            return { id, score: s, dense: denseRank[i] + 1, lex: lexRank[i] + 1 };
          });
          scores.sort((a, b) => b.score - a.score);
          const margin = scores[0].score - scores[1].score;
          const top3 = new Set(scores.slice(0, 3).map((s) => s.id));
          const denseTop = new Set(
            denseRank
              .map((r, i) => ({ r, id: docs[i] }))
              .sort((a, b) => a.r - b.r)
              .slice(0, 3)
              .map((x) => x.id)
          );
          let overlap = 0;
          top3.forEach((id) => {
            if (denseTop.has(id)) overlap += 1;
          });
          return {
            metrics: {
              top_doc: scores[0].id,
              margin: margin.toFixed(4),
              overlap: String(overlap),
            },
            viz: { type: "ranks", rows: scores },
          };
        },
      },
      chunk_overlap: {
        run(params) {
          const size = Math.max(50, Number(params.chunk_size) || 1000);
          const overlap = Math.min(size - 1, Math.max(0, Number(params.overlap) || 150));
          const docLen = 5000;
          const step = Math.max(1, size - overlap);
          const n = Math.ceil((docLen - overlap) / step);
          const dupRatio = overlap / size;
          const boundaryRisk = Math.max(0, 1 - overlap / (size * 0.35));
          const blocks = [];
          for (let i = 0, start = 0; i < Math.min(n, 18); i += 1, start += step) {
            blocks.push({ start: start / docLen, width: size / docLen });
          }
          return {
            metrics: {
              n_chunks: String(n),
              dup_ratio: dupRatio.toFixed(3),
              boundary_risk: boundaryRisk.toFixed(3),
            },
            viz: { type: "timeline", blocks },
          };
        },
      },
    };
  }

  function renderViz(el, viz) {
    el.innerHTML = "";
    if (!viz) return;
    if (viz.type === "bars") {
      const wrap = document.createElement("div");
      wrap.className = "bars";
      viz.values.forEach((v, i) => {
        const b = document.createElement("div");
        b.className = "bar";
        b.style.height = `${Math.max(4, v * 100)}%`;
        b.style.animationDelay = `${i * 0.03}s`;
        b.title = v.toFixed(3);
        wrap.appendChild(b);
      });
      el.appendChild(wrap);
      return;
    }
    if (viz.type === "heatmap") {
      const grid = document.createElement("div");
      grid.className = "heatmap";
      grid.style.gridTemplateColumns = `72px repeat(${viz.rows[0].length}, 1fr)`;
      viz.rows.forEach((row, ri) => {
        const lab = document.createElement("div");
        lab.style.fontFamily = "IBM Plex Mono, monospace";
        lab.style.fontSize = "0.7rem";
        lab.style.color = "#00e8ff";
        lab.textContent = viz.rowLabels[ri];
        grid.appendChild(lab);
        row.forEach((v) => {
          const c = document.createElement("div");
          c.className = "heat-cell";
          const g = Math.round(40 + v * 215);
          const r = Math.round(255 * (1 - v));
          c.style.background = `rgb(${r},${g},40)`;
          c.title = v.toFixed(3);
          grid.appendChild(c);
        });
      });
      el.appendChild(grid);
      return;
    }
    if (viz.type === "ranks") {
      const ol = document.createElement("ol");
      ol.className = "ranks";
      viz.rows.forEach((row) => {
        const li = document.createElement("li");
        li.textContent = `${row.id}  score=${row.score.toFixed(4)}  dense=#${row.dense}  lex=#${row.lex}`;
        ol.appendChild(li);
      });
      el.appendChild(ol);
      return;
    }
    if (viz.type === "timeline") {
      const tl = document.createElement("div");
      tl.className = "timeline";
      viz.blocks.forEach((b, i) => {
        const d = document.createElement("div");
        d.className = "chunk-block";
        d.style.left = `${b.start * 100}%`;
        d.style.width = `${Math.max(1.2, b.width * 100)}%`;
        d.style.opacity = String(0.35 + (i % 3) * 0.2);
        tl.appendChild(d);
      });
      el.appendChild(tl);
    }
  }

  function mountDemo(container, demo) {
    const engineMap = engines();
    const engine = engineMap[demo.engine];
    container.innerHTML = "";
    const title = document.createElement("p");
    title.style.fontFamily = "Syne, sans-serif";
    title.style.margin = "0 0 0.5rem";
    title.textContent = demo.title || demo.engine;
    container.appendChild(title);
    if (demo.description) {
      const d = document.createElement("p");
      d.style.color = "#bdbdb0";
      d.style.fontSize = "0.85rem";
      d.style.margin = "0 0 0.75rem";
      d.textContent = demo.description;
      container.appendChild(d);
    }

    const params = {};
    (demo.params || []).forEach((p) => {
      params[p.name] = p.default;
    });

    const controls = document.createElement("div");
    controls.className = "demo-controls";
    const metricsEl = document.createElement("div");
    metricsEl.className = "metric-row";
    const vizEl = document.createElement("div");

    function redraw() {
      if (!engine) {
        metricsEl.textContent = "Unknown engine — register via MCP.";
        return;
      }
      const out = engine.run(params);
      metricsEl.innerHTML = "";
      Object.entries(out.metrics || {}).forEach(([k, v]) => {
        const m = document.createElement("div");
        m.className = "metric";
        m.textContent = `${k}: ${v}`;
        metricsEl.appendChild(m);
      });
      renderViz(vizEl, out.viz);
    }

    (demo.params || []).forEach((p) => {
      const label = document.createElement("label");
      const name = document.createElement("span");
      name.textContent = p.label || p.name;
      const val = document.createElement("span");
      val.textContent = String(params[p.name]);
      const input = document.createElement("input");
      input.type = "range";
      input.min = p.min;
      input.max = p.max;
      input.step = p.step || 0.1;
      input.value = params[p.name];
      input.addEventListener("input", () => {
        params[p.name] = Number(input.value);
        val.textContent = String(params[p.name]);
        redraw();
      });
      label.appendChild(name);
      label.appendChild(val);
      label.appendChild(input);
      controls.appendChild(label);
    });

    container.appendChild(controls);
    container.appendChild(metricsEl);
    container.appendChild(vizEl);
    redraw();
  }

  global.AtlasDemos = { mountDemo, engines: engines() };
})(window);
