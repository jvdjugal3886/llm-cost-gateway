"""Self-contained live observability dashboard served at GET /dashboard."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LLM Cost & Latency Gateway — Dashboard</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #131a26;
      --border: #243044;
      --text: #e6edf7;
      --muted: #8ea0ba;
      --accent: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --red: #f87171;
      --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container { max-width: 1200px; margin: 0 auto; padding: 24px 20px 48px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 16px;
    }
    h1 { margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; }
    .subtitle { color: var(--muted); font-size: 0.88rem; margin-top: 2px; }
    .actions { display: flex; align-items: center; gap: 10px; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
      background: #172335; border: 1px solid var(--border); color: var(--accent);
    }
    button {
      cursor: pointer; border: 1px solid var(--border); border-radius: 8px;
      background: #1b2638; color: var(--text); padding: 7px 12px; font-size: 0.82rem; font-weight: 600;
    }
    button:hover { border-color: var(--accent); }
    button.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
    button.danger { color: var(--red); }
    .grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px; margin-bottom: 20px;
    }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
    }
    .kpi-label { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.5rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .green { color: var(--green); }
    .accent { color: var(--accent); }
    .amber { color: var(--amber); }
    .red { color: var(--red); }
    .two-col { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 16px; margin-bottom: 20px; }
    @media (max-width: 860px) { .two-col { grid-template-columns: 1fr; } }
    h2 { margin: 0 0 12px; font-size: 0.98rem; font-weight: 600; }
    textarea, input[type="text"] {
      width: 100%; background: #0d131f; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 10px 12px; font-size: 0.86rem; font-family: inherit;
    }
    textarea { min-height: 76px; resize: vertical; margin-bottom: 10px; }
    .bar-row { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }
    .bar-track { height: 10px; border-radius: 999px; background: #0d131f; overflow: hidden; border: 1px solid var(--border); }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
    .fill-cheap { background: var(--green); }
    .fill-mid { background: var(--accent); }
    .fill-frontier { background: var(--purple); }
    table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.03em; }
    .badge {
      display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
      border: 1px solid var(--border);
    }
    .b-cheap { color: var(--green); background: rgba(52,211,153,0.1); }
    .b-mid { color: var(--accent); background: rgba(56,189,248,0.1); }
    .b-frontier { color: var(--purple); background: rgba(167,139,250,0.12); }
    .b-cache { color: var(--amber); background: rgba(251,191,36,0.12); }
    .b-err { color: var(--red); background: rgba(248,113,113,0.12); }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.76rem; }
    .playground-out {
      margin-top: 10px; padding: 10px; border-radius: 8px; background: #0d131f;
      border: 1px solid var(--border); font-size: 0.8rem; display: none; white-space: pre-wrap;
    }
    .table-wrap { overflow-x: auto; }
    .empty { color: var(--muted); font-size: 0.84rem; padding: 10px 0; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Smart LLM Cost &amp; Latency Gateway</h1>
        <div class="subtitle">Live routing, semantic caching, prompt-prefix savings &amp; async batch DLQ observability</div>
      </div>
      <div class="actions">
        <span id="mode-pill" class="pill">loading…</span>
        <button id="refresh-btn">Refresh</button>
        <button id="clear-cache-btn" class="danger">Clear Cache</button>
      </div>
    </header>

    <section class="grid">
      <div class="card">
        <div class="kpi-label">Savings vs Baseline</div>
        <div id="kpi-savings-pct" class="kpi-value green">0.00%</div>
        <div id="kpi-savings-usd" class="kpi-sub">$0.000000 saved</div>
      </div>
      <div class="card">
        <div class="kpi-label">Total Cost</div>
        <div id="kpi-cost" class="kpi-value">$0.000000</div>
        <div id="kpi-baseline" class="kpi-sub">Baseline: $0.000000</div>
      </div>
      <div class="card">
        <div class="kpi-label">Requests</div>
        <div id="kpi-reqs" class="kpi-value">0</div>
        <div id="kpi-errors" class="kpi-sub">0 errors · 0% fallback</div>
      </div>
      <div class="card">
        <div class="kpi-label">Avg / p95 Latency</div>
        <div id="kpi-latency" class="kpi-value accent">0 ms</div>
        <div id="kpi-p95" class="kpi-sub">p95: 0 ms</div>
      </div>
      <div class="card">
        <div class="kpi-label">Semantic Cache Hit Rate</div>
        <div id="kpi-cache" class="kpi-value amber">0.0%</div>
        <div id="kpi-cache-split" class="kpi-sub">0 exact · 0 semantic</div>
      </div>
      <div class="card">
        <div class="kpi-label">Prompt-Prefix Hits</div>
        <div id="kpi-prefix" class="kpi-value">0</div>
        <div id="kpi-prefix-tok" class="kpi-sub">0 cached tokens</div>
      </div>
    </section>

    <section class="two-col">
      <div class="card">
        <h2>Try a Live Prompt</h2>
        <input id="sys-input" type="text" placeholder="Optional system prompt (repeated prefixes trigger prompt caching)" value="You are a concise backend engineering assistant." style="margin-bottom:8px;" />
        <textarea id="prompt-input" placeholder="Try: 'Classify sentiment: Fast support!' or 'Architect a distributed Kafka consumer with DLQ handling.'"></textarea>
        <div style="display:flex; gap:8px; align-items:center;">
          <button id="send-btn" class="primary">Send to /v1/chat/completions</button>
          <span id="send-status" class="subtitle"></span>
        </div>
        <div id="playground-out" class="playground-out"></div>
      </div>

      <div class="card">
        <h2>Tier Routing Distribution</h2>
        <div id="tier-bars"><div class="empty">No requests logged yet.</div></div>
      </div>
    </section>

    <section class="card" style="margin-bottom:20px;">
      <h2>Async Batch Jobs &amp; DLQ</h2>
      <div class="table-wrap" id="batches-wrap"><div class="empty">No batch jobs submitted yet.</div></div>
    </section>

    <section class="card">
      <h2>Recent Requests</h2>
      <div class="table-wrap" id="requests-wrap"><div class="empty">No requests logged yet.</div></div>
    </section>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }

    function tierBadge(tier) {
      const cls = tier === "cheap" ? "b-cheap" : tier === "frontier" ? "b-frontier" : "b-mid";
      return `<span class="badge ${cls}">${esc(tier)}</span>`;
    }

    async function loadAll() {
      const [health, metrics, reqs, batches] = await Promise.all([
        fetch("/health").then((r) => r.json()),
        fetch("/v1/metrics").then((r) => r.json()),
        fetch("/v1/requests?limit=20").then((r) => r.json()),
        fetch("/v1/batch?limit=10").then((r) => r.json()),
      ]);

      $("mode-pill").textContent = `mode: ${health.provider_mode}`;
      $("kpi-savings-pct").textContent = `${metrics.savings_pct.toFixed(2)}%`;
      $("kpi-savings-usd").textContent = `$${metrics.total_savings_usd.toFixed(6)} saved`;
      $("kpi-cost").textContent = `$${metrics.total_cost_usd.toFixed(6)}`;
      $("kpi-baseline").textContent = `Baseline: $${metrics.baseline_cost_usd.toFixed(6)}`;
      $("kpi-reqs").textContent = metrics.total_requests;
      $("kpi-errors").textContent = `${metrics.error_requests} errors · ${metrics.fallback_rate_pct}% fallback`;
      $("kpi-latency").textContent = `${metrics.avg_latency_ms.toFixed(1)} ms`;
      $("kpi-p95").textContent = `p95: ${metrics.p95_latency_ms.toFixed(1)} ms`;
      $("kpi-cache").textContent = `${metrics.cache_hit_rate_pct.toFixed(1)}%`;
      $("kpi-cache-split").textContent = `${metrics.exact_cache_hits} exact · ${metrics.semantic_cache_hits} semantic`;
      $("kpi-prefix").textContent = metrics.prompt_cache_hits;
      $("kpi-prefix-tok").textContent = `${metrics.total_cached_prefix_tokens} cached tokens`;

      if (!metrics.tier_breakdown.length) {
        $("tier-bars").innerHTML = `<div class="empty">No requests logged yet.</div>`;
      } else {
        $("tier-bars").innerHTML = metrics.tier_breakdown.map((t) => {
          const fill = t.tier === "cheap" ? "fill-cheap" : t.tier === "frontier" ? "fill-frontier" : "fill-mid";
          return `
            <div class="bar-row">
              <div class="bar-head">
                <span>${tierBadge(t.tier)} <strong>${t.requests}</strong> req (${t.share_pct}%)</span>
                <span class="mono">${t.avg_latency_ms.toFixed(1)} ms · $${t.total_cost_usd.toFixed(6)}</span>
              </div>
              <div class="bar-track"><div class="bar-fill ${fill}" style="width:${t.share_pct}%"></div></div>
            </div>`;
        }).join("");
      }

      if (!batches.length) {
        $("batches-wrap").innerHTML = `<div class="empty">No batch jobs submitted yet.</div>`;
      } else {
        $("batches-wrap").innerHTML = `
          <table>
            <thead><tr><th>Batch ID</th><th>Status</th><th>Items</th><th>DLQ</th><th>Cost</th><th>Savings</th><th>Action</th></tr></thead>
            <tbody>
              ${batches.map((b) => `
                <tr>
                  <td class="mono">${esc(b.batch_id)}</td>
                  <td><span class="badge ${b.dead_letter_items ? "b-err" : "b-cheap"}">${esc(b.status)}</span></td>
                  <td>${b.completed_items}/${b.total_items}</td>
                  <td class="${b.dead_letter_items ? "red" : ""}">${b.dead_letter_items}</td>
                  <td class="mono">$${b.total_cost_usd.toFixed(6)}</td>
                  <td class="mono green">$${b.total_savings_usd.toFixed(6)}</td>
                  <td>${b.dead_letter_items ? `<button onclick="requeueBatch('${esc(b.batch_id)}')">Requeue DLQ</button>` : "—"}</td>
                </tr>`).join("")}
            </tbody>
          </table>`;
      }

      if (!reqs.length) {
        $("requests-wrap").innerHTML = `<div class="empty">No requests logged yet.</div>`;
      } else {
        $("requests-wrap").innerHTML = `
          <table>
            <thead><tr><th>Request</th><th>Tier</th><th>Model</th><th>Cache</th><th>Latency</th><th>Cost</th><th>Savings</th><th>Reason</th></tr></thead>
            <tbody>
              ${reqs.map((r) => `
                <tr>
                  <td class="mono">${esc(r.request_id)}</td>
                  <td>${r.status === "ok" ? tierBadge(r.routed_tier) : `<span class="badge b-err">error</span>`}</td>
                  <td class="mono">${esc(r.served_model)}</td>
                  <td>${r.cache_hit ? `<span class="badge b-cache">${esc(r.cache_hit_type)}</span>` : (r.prompt_cache_hit ? `<span class="badge b-mid">prefix</span>` : "—")}</td>
                  <td class="mono">${r.latency_ms.toFixed(1)} ms</td>
                  <td class="mono">$${r.estimated_cost_usd.toFixed(6)}</td>
                  <td class="mono green">$${r.savings_usd.toFixed(6)}</td>
                  <td>${esc(r.routing_reason)}</td>
                </tr>`).join("")}
            </tbody>
          </table>`;
      }
    }

    async function requeueBatch(batchId) {
      await fetch(`/v1/batch/${batchId}/dlq/requeue`, { method: "POST" });
      await loadAll();
    }

    $("send-btn").addEventListener("click", async () => {
      const prompt = $("prompt-input").value.trim();
      if (!prompt) return;
      const sys = $("sys-input").value.trim();
      const messages = sys ? [{ role: "system", content: sys }, { role: "user", content: prompt }] : [{ role: "user", content: prompt }];
      $("send-status").textContent = "sending…";
      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: "auto", messages }),
        });
        const data = await res.json();
        const out = $("playground-out");
        out.style.display = "block";
        out.textContent = JSON.stringify({
          tier: data.gateway?.routed_tier,
          model: data.model,
          cache_hit: data.gateway?.cache_hit,
          cache_hit_type: data.gateway?.cache_hit_type,
          prompt_cache_hit: data.gateway?.prompt_cache_hit,
          latency_ms: data.gateway?.latency_ms,
          savings_pct: data.gateway?.savings_pct,
          reply: data.choices?.[0]?.message?.content,
        }, null, 2);
        $("send-status").textContent = `done (${data.gateway?.latency_ms} ms)`;
        await loadAll();
      } catch (err) {
        $("send-status").textContent = String(err);
      }
    });

    $("refresh-btn").addEventListener("click", loadAll);
    $("clear-cache-btn").addEventListener("click", async () => {
      await fetch("/v1/cache", { method: "DELETE" });
      await loadAll();
    });

    loadAll();
    setInterval(loadAll, 5000);
  </script>
</body>
</html>
"""
