"""Single-page HTML/CSS/JS template for SandVision Lab Viewer."""

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SandVision Lab Viewer — Modules 0–3</title>
  <style>
    :root {
      --bg: #0b1017;
      --panel: #131b26;
      --panel-2: #1a2433;
      --border: #283548;
      --text: #e6edf5;
      --muted: #93a4ba;
      --accent: #f59e0b;
      --accent-soft: rgba(245, 158, 11, 0.14);
      --green: #22c55e;
      --green-soft: rgba(34, 197, 94, 0.14);
      --blue: #38bdf8;
      --red: #f87171;
      --red-soft: rgba(248, 113, 113, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 16, 23, 0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 22px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-badge {
      width: 34px;
      height: 34px;
      border-radius: 8px;
      background: linear-gradient(135deg, #f59e0b, #d97706);
      color: #0b1017;
      font-weight: 800;
      display: grid;
      place-items: center;
      font-size: 15px;
    }
    .brand h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
      letter-spacing: 0.2px;
    }
    .brand p {
      margin: 0;
      font-size: 12px;
      color: var(--muted);
    }
    nav {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .tab-btn {
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { color: var(--text); border-color: #3f526d; }
    .tab-btn.active {
      background: var(--accent-soft);
      color: var(--accent);
      border-color: var(--accent);
    }
    main {
      max-width: 1480px;
      margin: 0 auto;
      padding: 20px 22px 48px;
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .notice {
      background: var(--panel);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 18px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 16px;
    }
    .kpi-label {
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    .kpi-val {
      font-size: 26px;
      font-weight: 700;
      margin: 6px 0 2px;
    }
    .kpi-sub {
      font-size: 12px;
      color: var(--muted);
    }
    .section-title {
      font-size: 15px;
      font-weight: 700;
      margin: 18px 0 10px;
      color: var(--text);
    }
    .two-col {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 16px;
    }
    @media (max-width: 1020px) {
      .two-col { grid-template-columns: 1fr; }
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
      background: var(--panel-2);
    }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
    }
    .pill.ok { background: var(--green-soft); color: var(--green); }
    .pill.warn { background: var(--accent-soft); color: var(--accent); }
    .pill.err { background: var(--red-soft); color: var(--red); }

    /* Explorer toolbar */
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      margin-bottom: 16px;
    }
    select, input[type="file"], button.btn {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 11px;
      font-size: 13px;
    }
    button.btn {
      cursor: pointer;
      font-weight: 600;
    }
    button.btn:hover { border-color: #4a6180; }
    button.btn.primary {
      background: var(--accent);
      color: #0b1017;
      border-color: var(--accent);
    }
    button.btn.primary:hover { filter: brightness(1.06); }
    label.chk {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      cursor: pointer;
    }
    .stage-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 14px;
      margin-top: 14px;
    }
    .img-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .img-card-head {
      padding: 9px 12px;
      background: var(--panel-2);
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12.5px;
      font-weight: 600;
    }
    .img-wrap {
      background: #070b10;
      aspect-ratio: 4 / 3;
      display: grid;
      place-items: center;
      overflow: hidden;
      cursor: zoom-in;
    }
    .img-wrap img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .img-empty {
      color: var(--muted);
      font-size: 12px;
    }
    .meta-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }
    .meta-box {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .meta-box .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .meta-box .v { font-size: 14px; font-weight: 600; margin-top: 3px; }

    /* Sheets & Live runner */
    .sheet-card { margin-bottom: 18px; }
    .sheet-card img {
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #070b10;
      cursor: zoom-in;
    }
    .runner-status {
      font-size: 13px;
      color: var(--muted);
      margin-left: auto;
    }
    .lightbox {
      position: fixed;
      inset: 0;
      background: rgba(5, 8, 13, 0.92);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 50;
      padding: 24px;
      cursor: zoom-out;
    }
    .lightbox.open { display: flex; }
    .lightbox img {
      max-width: 96vw;
      max-height: 92vh;
      border-radius: 8px;
      border: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-badge">SV</div>
      <div>
        <h1>SandVision Lab Viewer</h1>
        <p>Modules 0–3: Dataset Validation, 7×9 Calibration, Grid Suppression &amp; Segmentation</p>
      </div>
    </div>
    <nav>
      <button class="tab-btn active" data-tab="overview">Overview &amp; Metrics</button>
      <button class="tab-btn" data-tab="explorer">Stage Explorer (259)</button>
      <button class="tab-btn" data-tab="sheets">Category Sheets &amp; Review</button>
      <button class="tab-btn" data-tab="runner">Live Pipeline Runner</button>
    </nav>
  </header>

  <main>
    <!-- OVERVIEW -->
    <section id="tab-overview" class="tab-panel active">
      <div class="notice" id="disclaimer-banner">Loading dataset summary...</div>
      <div class="kpi-grid" id="kpi-grid"></div>
      <div class="two-col">
        <div class="card">
          <div class="section-title" style="margin-top:0">Per-Category Summary (53 M – 1700 M)</div>
          <div style="overflow-x:auto">
            <table id="cat-table">
              <thead>
                <tr>
                  <th>Category</th>
                  <th class="num">Min Area (px)</th>
                  <th class="num">Accepted</th>
                  <th class="num">Mean FG %</th>
                  <th class="num">Mean Proxy Score</th>
                  <th class="num">Grid Overlap</th>
                  <th>Methods Selected</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <div class="section-title" style="margin-top:0">Module 3 Method Comparison (Proxy)</div>
          <div style="overflow-x:auto">
            <table id="method-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th class="num">Selected</th>
                  <th class="num">Mean Proxy</th>
                  <th class="num">Mean FG %</th>
                  <th class="num">Edge Align</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
          <div class="section-title">Module 0 Distribution Charts</div>
          <div id="charts-box" style="display:grid; gap:10px;"></div>
        </div>
      </div>
    </section>

    <!-- STAGE EXPLORER -->
    <section id="tab-explorer" class="tab-panel">
      <div class="toolbar">
        <label style="font-size:13px;color:var(--muted)">Category:</label>
        <select id="exp-cat"></select>
        <label style="font-size:13px;color:var(--muted)">Image:</label>
        <select id="exp-img" style="min-width:250px"></select>
        <button class="btn" id="exp-prev">Prev</button>
        <button class="btn" id="exp-next">Next</button>
        <label class="chk"><input type="checkbox" id="exp-review-only" /> Review cases only</label>
        <button class="btn primary" id="exp-run-live" style="margin-left:auto">Run Live on This Sample</button>
      </div>
      <div class="meta-strip" id="exp-meta"></div>
      <div class="stage-grid" id="exp-stages"></div>
    </section>

    <!-- CATEGORY SHEETS & REVIEW -->
    <section id="tab-sheets" class="tab-panel">
      <div class="card" style="margin-bottom:16px">
        <div class="section-title" style="margin-top:0">Module 1 Review Queue (2 Cases in 106 M) &amp; Module 3 Review Queue (0 Cases)</div>
        <div id="review-list" style="display:grid; gap:12px"></div>
      </div>
      <div class="toolbar">
        <label style="font-size:13px;color:var(--muted)">Category Comparison Sheet:</label>
        <select id="sheet-cat"></select>
      </div>
      <div id="sheet-view"></div>
    </section>

    <!-- LIVE RUNNER -->
    <section id="tab-runner" class="tab-panel">
      <div class="notice">
        Live runs execute real <strong>Module 1 → Module 2 → Module 3</strong> code in an isolated scratch folder under <code>outputs/web_runs/</code>. Source <code>Raw Images/</code>, <code>dataset/</code>, and <code>outputs/reports/</code> remain untouched.
      </div>
      <div class="toolbar">
        <label style="font-size:13px;color:var(--muted)">Sample:</label>
        <select id="run-sample" style="min-width:260px"></select>
        <span style="color:var(--muted);font-size:12px">or upload:</span>
        <input type="file" id="run-file" accept=".jpg,.jpeg,.png,.webp" />
        <label style="font-size:13px;color:var(--muted)">Category:</label>
        <select id="run-cat"></select>
        <label class="chk"><input type="checkbox" id="run-bypass-m1" /> Bypass M1 (pre-cropped)</label>
        <button class="btn primary" id="run-btn">Run Modules 1 → 2 → 3 Live</button>
        <span class="runner-status" id="run-status">Ready</span>
      </div>
      <div class="meta-strip" id="run-meta"></div>
      <div class="stage-grid" id="run-stages"></div>
    </section>
  </main>

  <div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
    <img id="lightbox-img" src="" alt="Preview" />
  </div>

  <script>
    let SUMMARY = null;
    let ITEMS = [];
    let FILTERED = [];

    function openZoom(url) {
      if (!url) return;
      document.getElementById('lightbox-img').src = url;
      document.getElementById('lightbox').classList.add('open');
    }

    function fmt(v, digits = 2, suffix = '') {
      if (v === null || v === undefined || v === '') return '—';
      const n = Number(v);
      return Number.isFinite(n) ? `${n.toFixed(digits)}${suffix}` : String(v);
    }

    function statusPill(st) {
      if (st === 'accepted' || st === 'processed') return `<span class="pill ok">${st}</span>`;
      if (st === 'review' || st === 'warning') return `<span class="pill warn">${st}</span>`;
      return `<span class="pill err">${st || 'none'}</span>`;
    }

    function makeImgCard(title, badge, url) {
      return `
        <div class="img-card">
          <div class="img-card-head">
            <span>${title}</span>
            <span style="color:var(--muted);font-weight:500">${badge || ''}</span>
          </div>
          <div class="img-wrap" onclick="openZoom('${url || ''}')">
            ${url ? `<img src="${url}" loading="lazy" alt="${title}" />` : `<div class="img-empty">Not generated for this item</div>`}
          </div>
        </div>
      `;
    }

    // Tabs
    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
      });
    });

    async function init() {
      const [sumRes, itemsRes] = await Promise.all([
        fetch('/api/summary'),
        fetch('/api/items'),
      ]);
      SUMMARY = await sumRes.json();
      ITEMS = (await itemsRes.json()).items || [];
      renderOverview();
      initExplorer();
      initSheets();
      initRunner();
    }

    function renderOverview() {
      const c = SUMMARY.counts || {};
      const cal = SUMMARY.calibration_summary || {};
      const m3 = SUMMARY.module3_summary || {};
      document.getElementById('disclaimer-banner').innerHTML =
        `<strong>Metric Scope Note:</strong> ${m3.metric_disclaimer || ''} &nbsp;|&nbsp; Capture scale: <code>${fmt(cal.mean_microns_per_pixel, 2, ' µm/px')}</code> mean (53 µm particles are &lt; 1 px sub-Nyquist).`;

      const kpis = [
        ['Module 0 Raw Scan', `${c.raw_total || 0}`, '259 valid images across 9 categories (Mix excluded)'],
        ['Module 1 Cropped', `${c.m1_processed || 0} / ${c.raw_total || 0}`, `${c.m1_review || 0} review cases (106 M), 0 errors`],
        ['Physical Scale (M1)', `${fmt(cal.mean_pixels_per_inch, 2, ' PPI')}`, `Mean ${fmt(cal.mean_microns_per_pixel, 2, ' µm/px')} (7×9 1-inch grid)`],
        ['Module 2 Enhanced', `${c.m2_accepted || 0} / ${c.m1_processed || 0}`, '100% 10H×8V grid lock, SSIM ~0.9995'],
        ['Module 3 Segmented', `${c.m3_accepted || 0} / ${c.m2_accepted || 0}`, `0 review, 0 errors, uint8 {0,255}`],
        ['Mean Proxy Score (M3)', `${fmt(m3.mean_proxy_score, 4)}`, `Mean FG ${fmt(m3.mean_foreground_pct, 2, '%')}, Grid overlap ${fmt((m3.mean_grid_overlap || 0) * 100, 2, '%')}`],
      ];
      document.getElementById('kpi-grid').innerHTML = kpis.map(([lbl, val, sub]) => `
        <div class="card">
          <div class="kpi-label">${lbl}</div>
          <div class="kpi-val">${val}</div>
          <div class="kpi-sub">${sub}</div>
        </div>
      `).join('');

      const catBody = document.querySelector('#cat-table tbody');
      const m3Cats = SUMMARY.module3_categories || {};
      catBody.innerHTML = (SUMMARY.categories || []).map(cat => {
        const row = m3Cats[cat] || {};
        const methStr = Object.entries(row.methods_selected || {}).map(([k, v]) => `${k}: ${v}`).join(', ');
        return `
          <tr>
            <td><strong>${cat}</strong></td>
            <td class="num">${row.min_component_area_px ?? '—'}</td>
            <td class="num">${row.accepted ?? 0} / ${row.total ?? 0}</td>
            <td class="num">${fmt(row.mean_foreground_percentage, 2, '%')}</td>
            <td class="num">${fmt(row.mean_composite_proxy_score, 4)}</td>
            <td class="num">${fmt((row.mean_grid_overlap || 0) * 100, 2, '%')}</td>
            <td style="color:var(--muted);font-size:12px">${methStr}</td>
          </tr>
        `;
      }).join('');

      const methBody = document.querySelector('#method-table tbody');
      const meths = SUMMARY.module3_methods || {};
      methBody.innerHTML = Object.entries(meths).map(([name, m]) => `
        <tr>
          <td><code>${name}</code></td>
          <td class="num"><strong>${m.selected_count ?? 0}</strong> / ${m.evaluated_count ?? 0}</td>
          <td class="num">${fmt(m.mean_proxy_score, 4)}</td>
          <td class="num">${fmt(m.mean_foreground_percentage, 2, '%')}</td>
          <td class="num">${fmt(m.mean_boundary_edge_alignment, 4)}</td>
        </tr>
      `).join('');

      document.getElementById('charts-box').innerHTML = (SUMMARY.charts || []).map(ch => `
        <div class="img-wrap" style="aspect-ratio:auto;border:1px solid var(--border);border-radius:8px;padding:6px" onclick="openZoom('${ch.url}')">
          <img src="${ch.url}" alt="${ch.name}" style="max-height:220px" />
        </div>
      `).join('');
    }

    function initExplorer() {
      const catSel = document.getElementById('exp-cat');
      catSel.innerHTML = `<option value="ALL">All Categories (${ITEMS.length})</option>` +
        (SUMMARY.categories || []).map(c => `<option value="${c}">${c}</option>`).join('');
      catSel.value = '1700 M';

      document.getElementById('exp-cat').addEventListener('change', rebuildItemList);
      document.getElementById('exp-review-only').addEventListener('change', rebuildItemList);
      document.getElementById('exp-img').addEventListener('change', renderCurrentItem);
      document.getElementById('exp-prev').addEventListener('click', () => stepItem(-1));
      document.getElementById('exp-next').addEventListener('click', () => stepItem(1));
      document.getElementById('exp-run-live').addEventListener('click', () => {
        const key = document.getElementById('exp-img').value;
        if (!key) return;
        document.getElementById('run-sample').value = key;
        document.querySelector('[data-tab="runner"]').click();
        executeLiveRun(key);
      });
      rebuildItemList();
    }

    function rebuildItemList() {
      const cat = document.getElementById('exp-cat').value;
      const revOnly = document.getElementById('exp-review-only').checked;
      FILTERED = ITEMS.filter(it => {
        if (cat !== 'ALL' && it.category !== cat) return false;
        if (revOnly && it.m1_status === 'processed' && it.m3_status !== 'review') return false;
        return true;
      });
      const imgSel = document.getElementById('exp-img');
      imgSel.innerHTML = FILTERED.map(it =>
        `<option value="${it.key}">${it.category} / ${it.filename} (${it.m3_status || it.m1_status})</option>`
      ).join('');
      renderCurrentItem();
    }

    function stepItem(delta) {
      if (!FILTERED.length) return;
      const imgSel = document.getElementById('exp-img');
      const idx = Math.max(0, Math.min(FILTERED.length - 1, imgSel.selectedIndex + delta));
      imgSel.selectedIndex = idx;
      renderCurrentItem();
    }

    function renderCurrentItem() {
      const key = document.getElementById('exp-img').value;
      const it = ITEMS.find(x => x.key === key);
      if (!it) {
        document.getElementById('exp-meta').innerHTML = '';
        document.getElementById('exp-stages').innerHTML = '<div class="card">No items match filter.</div>';
        return;
      }
      const a = it.artifacts || {};
      document.getElementById('exp-meta').innerHTML = `
        <div class="meta-box"><div class="k">Image / Split</div><div class="v">${it.category} / ${it.split || '—'}</div></div>
        <div class="meta-box"><div class="k">Dimensions &amp; Scale</div><div class="v">${it.width || '—'}×${it.height || '—'} | ${fmt(it.microns_per_pixel, 2, ' µm/px')}</div></div>
        <div class="meta-box"><div class="k">Module 1 / 2 / 3</div><div class="v">${statusPill(it.m1_status)} ${statusPill(it.m2_status)} ${statusPill(it.m3_status)}</div></div>
        <div class="meta-box"><div class="k">Selected Method</div><div class="v"><code>${it.m3_selected_method || '—'}</code></div></div>
        <div class="meta-box"><div class="k">FG % &amp; Components</div><div class="v">${fmt(it.m3_foreground_pct, 2, '%')} (${it.m3_components ?? '—'})</div></div>
        <div class="meta-box"><div class="k">Proxy Score &amp; Grid</div><div class="v">${fmt(it.m3_proxy_score, 4)} (grid ${fmt((it.m3_grid_overlap || 0) * 100, 2, '%')})</div></div>
      `;
      document.getElementById('exp-stages').innerHTML = [
        makeImgCard('1. Raw Source Photo (Read-Only)', it.filename, a.raw),
        makeImgCard('2. Module 1 Rectified 7×9 Crop', `${fmt(it.pixels_per_inch, 1, ' PPI')}`, a.processed || a.m1_debug_marker),
        makeImgCard('3. Module 2 Enhanced (Grid-Suppressed)', `SSIM ${fmt(it.m2_non_grid_ssim, 4)}`, a.enhanced),
        makeImgCard('4. Module 2 Detected Grid Mask', `Conf ${fmt(it.m2_grid_confidence, 4)}`, a.grid_mask),
        makeImgCard('5. Module 3 Final Binary Mask {0,255}', `${fmt(it.m3_foreground_pct, 2, '%')} FG`, a.m3_mask),
        makeImgCard('6. Module 3 Foreground Overlay', it.m3_selected_method || '', a.m3_overlay),
        makeImgCard('7. Module 3 Candidate Comparison', 'Otsu / Adaptive / Color / Illum', a.m3_candidates),
        makeImgCard('8. Module 3 Full Comparison Sheet', 'Proxy Diagnostics', a.m3_comparison || a.m1_debug_quality),
      ].join('');
    }

    function initSheets() {
      const rev = SUMMARY.review_items || [];
      document.getElementById('review-list').innerHTML = rev.length
        ? rev.map(it => {
            const a = it.artifacts || {};
            return `
              <div style="border:1px solid var(--border);border-radius:10px;padding:12px;background:var(--panel-2)">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                  <strong>${it.key}</strong>
                  <span>${statusPill(it.m1_status)} &nbsp; <code>${it.m1_reasons || ''}</code></span>
                </div>
                <div class="stage-grid">
                  ${makeImgCard('Review Original', it.filename, a.m1_review || a.raw)}
                  ${makeImgCard('Marker Detection Debug', it.m1_reasons, a.m1_debug_marker)}
                  ${makeImgCard('Quality Debug', it.m1_status, a.m1_debug_quality)}
                </div>
              </div>
            `;
          }).join('')
        : '<div style="color:var(--muted)">No review items.</div>';

      const sel = document.getElementById('sheet-cat');
      sel.innerHTML = (SUMMARY.categories || []).map(c => `<option value="${c}">${c}</option>`).join('');
      sel.value = '1700 M';
      sel.addEventListener('change', renderSheet);
      renderSheet();
    }

    function renderSheet() {
      const cat = document.getElementById('sheet-cat').value;
      const entry = (SUMMARY.category_sheets || []).find(s => s.category === cat) || {};
      document.getElementById('sheet-view').innerHTML = `
        <div class="card sheet-card">
          <div class="section-title" style="margin-top:0">Module 3 Segmentation Sheet — ${cat}</div>
          ${entry.m3_sheet ? `<img src="${entry.m3_sheet}" onclick="openZoom('${entry.m3_sheet}')" />` : '<div class="img-empty">No sheet</div>'}
        </div>
        <div class="card sheet-card">
          <div class="section-title" style="margin-top:0">Module 2 Enhancement Sheet — ${cat}</div>
          ${entry.m2_sheet ? `<img src="${entry.m2_sheet}" onclick="openZoom('${entry.m2_sheet}')" />` : '<div class="img-empty">No sheet</div>'}
        </div>
      `;
    }

    function initRunner() {
      const sampleSel = document.getElementById('run-sample');
      sampleSel.innerHTML = `<option value="">-- Choose a Raw Images sample --</option>` +
        ITEMS.map(it => `<option value="${it.key}">${it.category} / ${it.filename}</option>`).join('');
      sampleSel.value = '1700 M/IMG20261028155902.jpg';

      const catSel = document.getElementById('run-cat');
      catSel.innerHTML = (SUMMARY.categories || []).map(c => `<option value="${c}">${c}</option>`).join('');
      catSel.value = '1700 M';

      sampleSel.addEventListener('change', () => {
        const it = ITEMS.find(x => x.key === sampleSel.value);
        if (it) catSel.value = it.category;
      });
      document.getElementById('run-btn').addEventListener('click', () => executeLiveRun());
    }

    async function executeLiveRun(overrideKey = null) {
      const btn = document.getElementById('run-btn');
      const st = document.getElementById('run-status');
      const fileInput = document.getElementById('run-file');
      const sampleKey = overrideKey || document.getElementById('run-sample').value;
      const cat = document.getElementById('run-cat').value;
      const bypassM1 = document.getElementById('run-bypass-m1').checked;

      let payload = { category: cat, bypass_m1: bypassM1 };
      if (!overrideKey && fileInput.files && fileInput.files[0]) {
        const f = fileInput.files[0];
        const b64 = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(r.result);
          r.onerror = reject;
          r.readAsDataURL(f);
        });
        payload.image_b64 = b64;
        payload.filename = f.name;
      } else if (sampleKey) {
        payload.sample_key = sampleKey;
      } else {
        st.textContent = 'Select a dataset image or choose a local file first.';
        return;
      }

      btn.disabled = true;
      st.textContent = 'Running Modules 1 -> 2 -> 3 live...';
      try {
        const res = await fetch('/api/run-live', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Run failed');
        st.textContent = `Completed (${data.status}) in ${fmt(data.total_elapsed_ms, 0, ' ms')}`;
        renderLiveResult(data);
      } catch (err) {
        st.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    function renderLiveResult(data) {
      const m1 = data.module1 || {};
      const m2 = data.module2 || {};
      const m3 = data.module3 || {};
      const s = data.stages || {};
      document.getElementById('run-meta').innerHTML = `
        <div class="meta-box"><div class="k">Run / File</div><div class="v">${data.filename} (${data.category})</div></div>
        <div class="meta-box"><div class="k">Module 1 (ms: ${fmt(m1.elapsed_ms, 0)})</div><div class="v">${statusPill(m1.status)} ${fmt(m1.pixels_per_inch, 1, ' PPI')} / ${fmt(m1.microns_per_pixel, 1, ' µm/px')}</div></div>
        <div class="meta-box"><div class="k">Module 2 (ms: ${fmt(m2.elapsed_ms, 0)})</div><div class="v">${m2.status ? `${statusPill(m2.status)} ${m2.horizontal_lines}H×${m2.vertical_lines}V | SSIM ${fmt(m2.non_grid_ssim, 4)}` : 'Not run'}</div></div>
        <div class="meta-box"><div class="k">Module 3 (ms: ${fmt(m3.elapsed_ms, 0)})</div><div class="v">${m3.status ? `${statusPill(m3.status)} <code>${m3.selected_method}</code>` : 'Not run'}</div></div>
        <div class="meta-box"><div class="k">FG % &amp; Components</div><div class="v">${m3.status ? `${fmt(m3.foreground_percentage, 2, '%')} (${m3.connected_component_count})` : '—'}</div></div>
        <div class="meta-box"><div class="k">Proxy Score (No GT)</div><div class="v">${m3.status ? `${fmt(m3.composite_proxy_score, 4)} (grid ${fmt((m3.grid_region_overlap || 0) * 100, 2, '%')})` : '—'}</div></div>
      `;
      document.getElementById('run-stages').innerHTML = [
        makeImgCard('Input Photo', data.filename, s.input),
        makeImgCard('Module 1 Marker Detection', m1.status, s.m1_marker),
        makeImgCard('Module 1 Rectified Crop', `${m1.width || '—'}×${m1.height || '—'}`, s.m1_crop),
        makeImgCard('Module 2 Enhanced', `Conf ${fmt(m2.grid_confidence, 4)}`, s.m2_enhanced),
        makeImgCard('Module 2 Grid Mask', `${m2.horizontal_lines || 0}H × ${m2.vertical_lines || 0}V`, s.m2_grid_mask),
        makeImgCard('Module 3 Final Mask {0,255}', `${fmt(m3.foreground_percentage, 2, '%')} FG`, s.m3_mask),
        makeImgCard('Module 3 Foreground Overlay', m3.selected_method || '', s.m3_overlay),
      ].join('');
    }

    init();
  </script>
</body>
</html>
"""
