'use strict';

/**
 * Interactive Research Map (Bubbles + Modalities + Swimlane Timeline)
 * Inspired by xuyiqing/research-map, built with vanilla JS + inline SVG
 * directly from assets/data/publications.json.
 */
(function (global) {
  const STOPWORDS = new Set([
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'for', 'from',
    'how', 'in', 'into', 'is', 'it', 'its', 'more', 'much', 'not', 'of',
    'on', 'or', 'our', 'over', 'paper', 'present', 'propose', 'study',
    'that', 'the', 'their', 'this', 'to', 'toward', 'towards', 'using',
    'via', 'we', 'what', 'when', 'where', 'which', 'while', 'with', 'work'
  ]);

  const TRACK_PALETTE = {
    perception: {
      color: '#b8860b',
      halo: 'rgba(184, 134, 11, 0.11)',
      haloStroke: 'rgba(184, 134, 11, 0.28)'
    },
    reasoning: {
      color: '#8e5a9f',
      halo: 'rgba(142, 90, 159, 0.11)',
      haloStroke: 'rgba(142, 90, 159, 0.28)'
    },
    applications: {
      color: '#2c7a7b',
      halo: 'rgba(44, 122, 123, 0.11)',
      haloStroke: 'rgba(44, 122, 123, 0.28)'
    }
  };

  const MODALITIES = [
    { id: 'visual', label: 'Visual', icon: 'eye-outline', color: '#3b74b8', bg: 'rgba(59, 116, 184, 0.10)', stroke: 'rgba(59, 116, 184, 0.36)' },
    { id: 'audio', label: 'Audio', icon: 'volume-high-outline', color: '#c85a3f', bg: 'rgba(200, 90, 63, 0.10)', stroke: 'rgba(200, 90, 63, 0.36)' },
    { id: 'gaze', label: 'Gaze', icon: 'scan-outline', color: '#b07d09', bg: 'rgba(176, 125, 9, 0.10)', stroke: 'rgba(176, 125, 9, 0.36)' },
    { id: 'text', label: 'Text', icon: 'chatbubble-ellipses-outline', color: '#2a7b78', bg: 'rgba(42, 123, 120, 0.10)', stroke: 'rgba(42, 123, 120, 0.36)' }
  ];
  const MODALITY_BY_ID = new Map(MODALITIES.map(m => [m.id, m]));

  function escapeText(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function isPreprint(pub) {
    const tag = (pub.venue || pub.tag || '').toLowerCase();
    return tag.includes('preprint') || tag.includes('working paper');
  }

  function getYear(pub) {
    const y = parseInt((pub.date || '').slice(0, 4), 10);
    return Number.isFinite(y) ? y : 2025;
  }

  function getPaperModalities(pub) {
    if (!Array.isArray(pub.modalities)) return [];
    return pub.modalities
      .map(m => String(m).toLowerCase().trim())
      .filter(m => MODALITY_BY_ID.has(m));
  }

  function shortTitle(title) {
    if (!title) return '';
    const colonIdx = title.indexOf(':');
    if (colonIdx > 3 && colonIdx <= 34) {
      return title.slice(0, colonIdx);
    }
    const qIdx = title.indexOf('?');
    if (qIdx > 3 && qIdx <= 42) {
      return title.slice(0, qIdx + 1);
    }
    if (title.length <= 38) return title;
    return title.slice(0, 36).replace(/\s+\S*$/, '') + '…';
  }

  function tokenize(text) {
    return String(text || '')
      .toLowerCase()
      .replace(/[^a-z0-9\s-]/g, ' ')
      .split(/\s+/)
      .filter(w => w.length > 2 && !STOPWORDS.has(w));
  }

  function computePaperLinks(papers, maxNeighbors = 3, minSim = 0.05) {
    const docs = papers.map(p => tokenize(`${p.title || ''} ${p.title || ''} ${p.description || ''}`));
    const N = docs.length;
    const df = new Map();

    docs.forEach(tokens => {
      const seen = new Set(tokens);
      seen.forEach(tok => df.set(tok, (df.get(tok) || 0) + 1));
    });

    const vectors = docs.map(tokens => {
      const tf = new Map();
      tokens.forEach(tok => tf.set(tok, (tf.get(tok) || 0) + 1));
      const vec = new Map();
      let normSq = 0;
      tf.forEach((count, tok) => {
        const idf = Math.log((N + 1) / ((df.get(tok) || 0) + 1)) + 1;
        const val = count * idf;
        vec.set(tok, val);
        normSq += val * val;
      });
      return { vec, norm: Math.sqrt(normSq) || 1 };
    });

    const simMatrix = Array.from({ length: N }, () => new Float32Array(N));
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        let dot = 0;
        vectors[i].vec.forEach((v, tok) => {
          const u = vectors[j].vec.get(tok);
          if (u) dot += v * u;
        });
        const sim = dot / (vectors[i].norm * vectors[j].norm);
        simMatrix[i][j] = sim;
        simMatrix[j][i] = sim;
      }
    }

    const edgeSet = new Map();
    for (let i = 0; i < N; i++) {
      const candidates = [];
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        if (simMatrix[i][j] >= minSim) {
          candidates.push({ j, sim: simMatrix[i][j] });
        }
      }
      candidates.sort((a, b) => b.sim - a.sim);
      candidates.slice(0, maxNeighbors).forEach(({ j, sim }) => {
        const a = Math.min(i, j);
        const b = Math.max(i, j);
        const key = `${a}-${b}`;
        if (!edgeSet.has(key) || edgeSet.get(key).sim < sim) {
          edgeSet.set(key, { source: a, target: b, sim });
        }
      });
    }

    return [...edgeSet.values()];
  }

  function packDotsInCircle(count, cx, cy, dotRadius) {
    if (count === 0) return [];
    if (count === 1) return [{ x: cx, y: cy }];
    if (count === 2) {
      const d = dotRadius * 1.45;
      return [{ x: cx - d, y: cy }, { x: cx + d, y: cy }];
    }
    if (count === 3) {
      const d = dotRadius * 1.55;
      return [
        { x: cx, y: cy - d * 0.85 },
        { x: cx - d * 0.95, y: cy + d * 0.72 },
        { x: cx + d * 0.95, y: cy + d * 0.72 }
      ];
    }
    if (count === 4) {
      const d = dotRadius * 1.55;
      return [
        { x: cx - d, y: cy - d * 0.75 },
        { x: cx + d, y: cy - d * 0.75 },
        { x: cx - d, y: cy + d * 0.85 },
        { x: cx + d, y: cy + d * 0.85 }
      ];
    }

    const pts = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const step = dotRadius * 2.35;
    for (let i = 0; i < count; i++) {
      const r = i === 0 ? 0 : step * Math.sqrt(i);
      const theta = i * goldenAngle - Math.PI / 5;
      pts.push({
        x: cx + r * Math.cos(theta),
        y: cy + r * Math.sin(theta)
      });
    }
    const avgX = pts.reduce((s, p) => s + p.x, 0) / pts.length;
    const avgY = pts.reduce((s, p) => s + p.y, 0) / pts.length;
    return pts.map(p => ({ x: p.x - (avgX - cx), y: p.y - (avgY - cy) }));
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs).forEach(([k, v]) => {
      if (v !== undefined && v !== null) el.setAttribute(k, String(v));
    });
    return el;
  }

  function renderResearchMap(host, items, tracks, options = {}) {
    if (!host || !Array.isArray(items) || !items.length) return;

    const onThemeFocus = typeof options.onThemeFocus === 'function' ? options.onThemeFocus : null;
    const onOpenCite = typeof options.onOpenCite === 'function' ? options.onOpenCite : null;
    const formatAuthors = typeof options.formatAuthors === 'function'
      ? options.formatAuthors
      : authors => (authors || []).map(escapeText).join(', ');
    const parseVenue = typeof options.parseVenue === 'function'
      ? options.parseVenue
      : p => ({ venue: p.venue || p.tag || '', award: '' });
    const getSlug = typeof options.getSlug === 'function'
      ? options.getSlug
      : title => String(title || '').toLowerCase().replace(/[^a-z0-9]+/g, '-');

    const papers = [...items].sort((a, b) => (b.date || '').localeCompare(a.date || ''));
    const paperModalities = papers.map(getPaperModalities);
    const links = computePaperLinks(papers, 3, 0.05);

    const trackList = (tracks || []).map(t => ({
      ...t,
      ...(TRACK_PALETTE[t.id] || TRACK_PALETTE.reasoning)
    }));
    const trackById = new Map(trackList.map(t => [t.id, t]));

    // Modality paper counts
    const modalityCounts = new Map(MODALITIES.map(m => [m.id, 0]));
    paperModalities.forEach(mods => {
      mods.forEach(m => modalityCounts.set(m, (modalityCounts.get(m) || 0) + 1));
    });

    const neighbors = new Map();
    papers.forEach((_, idx) => neighbors.set(idx, new Set()));
    links.forEach(e => {
      neighbors.get(e.source).add(e.target);
      neighbors.get(e.target).add(e.source);
    });

    const crossWeight = new Map();
    links.forEach(e => {
      const ta = papers[e.source].theme || 'perception';
      const tb = papers[e.target].theme || 'perception';
      if (ta === tb) return;
      const key = [ta, tb].sort().join('|');
      crossWeight.set(key, (crossWeight.get(key) || 0) + 1);
    });

    const state = {
      view: 'map',                   // 'map' | 'modalities' | 'timeline'
      hoveredIndex: null,
      focusedTheme: null,            // track id or null
      selectedModalities: new Set(), // multi-select modality filter
      selectedIndex: null            // paper index for floating card
    };

    const modalityPillsHTML = MODALITIES.map(m => `
      <button type="button" class="rmap-mod-pill" data-rmap-mod="${m.id}" style="--mod-color: ${m.color}; --mod-bg: ${m.bg}; --mod-stroke: ${m.stroke};" aria-pressed="false">
        <ion-icon name="${m.icon}" aria-hidden="true"></ion-icon>
        <span>${m.label}</span>
        <span class="rmap-mod-count">${modalityCounts.get(m.id) || 0}</span>
      </button>
    `).join('');

    host.innerHTML = `
      <div class="rmap">
        <div class="rmap-toolbar" role="region" aria-label="Filter by modality">
          <span class="rmap-toolbar-label">Modalities:</span>
          <div class="rmap-mod-pills">
            <button type="button" class="rmap-mod-pill rmap-mod-pill--all active" data-rmap-mod="all" aria-pressed="true">All</button>
            ${modalityPillsHTML}
          </div>
          <span class="rmap-filter-status" data-rmap-filter-status aria-live="polite"></span>
        </div>
        <div class="rmap-stage" data-rmap-stage></div>
        <div class="rmap-footer">
          <div class="rmap-legend" aria-label="Paper status legend">
            <span class="rmap-legend-item">
              <span class="rmap-legend-dot rmap-legend-dot--pub" aria-hidden="true"></span>
              Published
            </span>
            <span class="rmap-legend-item">
              <span class="rmap-legend-dot rmap-legend-dot--pre" aria-hidden="true"></span>
              Preprint / Survey
            </span>
          </div>
          <div class="rmap-hint">Hover a dot for links &middot; Click for details</div>
          <div class="rmap-mode-switch" role="tablist" aria-label="Research map view">
            <button type="button" class="rmap-mode-btn active" data-rmap-view="map" role="tab" aria-selected="true">Map</button>
            <span class="rmap-mode-sep" aria-hidden="true">&middot;</span>
            <button type="button" class="rmap-mode-btn" data-rmap-view="modalities" role="tab" aria-selected="false">Modalities</button>
            <span class="rmap-mode-sep" aria-hidden="true">&middot;</span>
            <button type="button" class="rmap-mode-btn" data-rmap-view="timeline" role="tab" aria-selected="false">Timeline</button>
          </div>
        </div>
        <div class="rmap-pop" data-rmap-pop aria-hidden="true" role="dialog" aria-label="Paper details"></div>
      </div>
    `;

    const stage = host.querySelector('[data-rmap-stage]');
    const pop = host.querySelector('[data-rmap-pop]');
    const modeBtns = [...host.querySelectorAll('[data-rmap-view]')];
    const modBtns = [...host.querySelectorAll('[data-rmap-mod]')];
    const filterStatusEl = host.querySelector('[data-rmap-filter-status]');

    let dotEls = [];       // array of { g, pos, theme, idx }
    let dotByIdx = new Map();
    let linkEls = [];
    let spokeEls = [];     // array of { el, idx, mod }
    let hubEls = new Map(); // mod id -> SVG g
    let bandEls = [];
    let haloEls = new Map();
    let labelEls = new Map();
    let hoverLabelEl = null;

    function matchesModalityFilter(idx) {
      if (state.selectedModalities.size === 0) return true;
      const mods = paperModalities[idx] || [];
      for (const req of state.selectedModalities) {
        if (!mods.includes(req)) return false;
      }
      return true;
    }

    function matchesActiveFilters(idx) {
      const themeOk = !state.focusedTheme || (papers[idx].theme || 'perception') === state.focusedTheme;
      return themeOk && matchesModalityFilter(idx);
    }

    function updateFilterPillsUI() {
      const hasMods = state.selectedModalities.size > 0;
      modBtns.forEach(btn => {
        const mod = btn.dataset.rmapMod;
        const isActive = mod === 'all' ? !hasMods : state.selectedModalities.has(mod);
        btn.classList.toggle('active', isActive);
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      });

      if (filterStatusEl) {
        if (!hasMods) {
          filterStatusEl.textContent = '';
        } else {
          const matchCount = papers.reduce((acc, _, idx) => acc + (matchesModalityFilter(idx) ? 1 : 0), 0);
          const names = [...state.selectedModalities].map(id => MODALITY_BY_ID.get(id)?.label || id).join(' + ');
          filterStatusEl.textContent = `${names}: ${matchCount} ${matchCount === 1 ? 'paper' : 'papers'}`;
        }
      }
    }

    function toggleModality(modId) {
      if (modId === 'all') {
        state.selectedModalities.clear();
      } else if (state.selectedModalities.has(modId)) {
        state.selectedModalities.delete(modId);
      } else {
        state.selectedModalities.add(modId);
      }
      state.selectedIndex = null;
      closePop(false);
      updateFilterPillsUI();
      applyVisualState();
    }

    function resetLayers() {
      dotEls = [];
      dotByIdx = new Map();
      linkEls = [];
      spokeEls = [];
      hubEls = new Map();
      bandEls = [];
      haloEls = new Map();
      labelEls = new Map();
      hoverLabelEl = null;
    }

    function buildMapSVG() {
      resetLayers();
      const W = 720;
      const H = 370;
      const dotR = 9.5;

      const centers = {
        perception: { x: 215, y: 128, labelPos: 'top' },
        reasoning: { x: 505, y: 128, labelPos: 'top' },
        applications: { x: 360, y: 256, labelPos: 'bottom' }
      };

      const grouped = new Map(trackList.map(t => [t.id, []]));
      papers.forEach((p, idx) => {
        const tid = grouped.has(p.theme) ? p.theme : trackList[0].id;
        grouped.get(tid).push({ paper: p, idx });
      });

      const nodePos = new Array(papers.length);
      const haloRadii = new Map();

      trackList.forEach(track => {
        const c = centers[track.id] || { x: W / 2, y: H / 2 };
        const bucket = grouped.get(track.id) || [];
        const pts = packDotsInCircle(bucket.length, c.x, c.y, dotR);
        let maxDist = 0;
        bucket.forEach((entry, k) => {
          nodePos[entry.idx] = pts[k];
          const dist = Math.hypot(pts[k].x - c.x, pts[k].y - c.y);
          if (dist > maxDist) maxDist = dist;
        });
        haloRadii.set(track.id, Math.max(54, maxDist + dotR + 22));
      });

      const svg = svgEl('svg', {
        class: 'rmap-svg',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': 'Interactive research map showing three research tracks and paper connections'
      });

      // Layer 1: Cross-theme curved bands
      const bandLayer = svgEl('g', { class: 'rmap-bands' });
      for (let i = 0; i < trackList.length; i++) {
        for (let j = i + 1; j < trackList.length; j++) {
          const ta = trackList[i];
          const tb = trackList[j];
          const ca = centers[ta.id];
          const cb = centers[tb.id];
          const ra = haloRadii.get(ta.id);
          const rb = haloRadii.get(tb.id);
          const dx = cb.x - ca.x;
          const dy = cb.y - ca.y;
          const dist = Math.hypot(dx, dy) || 1;
          const ux = dx / dist;
          const uy = dy / dist;

          const sx = ca.x + ux * (ra + 4);
          const sy = ca.y + uy * (ra + 4);
          const ex = cb.x - ux * (rb + 4);
          const ey = cb.y - uy * (rb + 4);

          const midX = (sx + ex) / 2;
          const midY = (sy + ey) / 2;
          const ctrlX = midX + (W / 2 - midX) * 0.22;
          const ctrlY = midY + (175 - midY) * 0.22;

          const key = [ta.id, tb.id].sort().join('|');
          const weight = crossWeight.get(key) || 1;
          const strokeWidth = Math.min(8, 2 + weight * 1.4);

          const path = svgEl('path', {
            class: 'rmap-band',
            d: `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`,
            'stroke-width': strokeWidth.toFixed(1),
            'data-themes': `${ta.id} ${tb.id}`
          });
          bandLayer.appendChild(path);
          bandEls.push(path);
        }
      }
      svg.appendChild(bandLayer);

      // Layer 2: Theme halos & labels
      const haloLayer = svgEl('g', { class: 'rmap-halos' });
      trackList.forEach(track => {
        const c = centers[track.id];
        const r = haloRadii.get(track.id);

        const circle = svgEl('circle', {
          class: 'rmap-halo',
          cx: c.x,
          cy: c.y,
          r: r.toFixed(1),
          fill: track.halo,
          stroke: track.haloStroke,
          'data-theme': track.id
        });
        circle.addEventListener('click', event => {
          event.stopPropagation();
          toggleThemeFocus(track.id);
        });
        haloLayer.appendChild(circle);
        haloEls.set(track.id, circle);

        const label = svgEl('text', {
          class: 'rmap-theme-label',
          x: c.x,
          y: c.labelPos === 'top' ? (c.y - r - 14) : (c.y + r + 22),
          fill: track.color,
          'text-anchor': 'middle',
          'data-theme': track.id
        });
        label.textContent = track.title;
        label.addEventListener('click', event => {
          event.stopPropagation();
          toggleThemeFocus(track.id);
        });
        haloLayer.appendChild(label);
        labelEls.set(track.id, label);
      });
      svg.appendChild(haloLayer);

      // Layer 3: Paper similarity links
      const linkLayer = svgEl('g', { class: 'rmap-links' });
      linkEls = links.map(e => {
        const pa = nodePos[e.source];
        const pb = nodePos[e.target];
        const mx = (pa.x + pb.x) / 2;
        const my = (pa.y + pb.y) / 2 - 14;
        const path = svgEl('path', {
          class: 'rmap-link',
          d: `M ${pa.x.toFixed(1)} ${pa.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${pb.x.toFixed(1)} ${pb.y.toFixed(1)}`,
          'data-source': e.source,
          'data-target': e.target
        });
        linkLayer.appendChild(path);
        return path;
      });
      svg.appendChild(linkLayer);

      // Layer 4: Paper dots
      const dotLayer = svgEl('g', { class: 'rmap-dots' });
      papers.forEach((p, idx) => {
        const pos = nodePos[idx];
        const track = trackById.get(p.theme) || trackList[0];
        const entry = createDotNode(p, idx, pos, track, dotR);
        dotLayer.appendChild(entry.g);
        dotEls.push(entry);
        dotByIdx.set(idx, entry);
      });
      svg.appendChild(dotLayer);

      hoverLabelEl = svgEl('text', {
        class: 'rmap-hover-label',
        'text-anchor': 'middle',
        visibility: 'hidden'
      });
      svg.appendChild(hoverLabelEl);

      svg.addEventListener('click', () => {
        if (state.focusedTheme) toggleThemeFocus(null);
        closePop();
      });

      stage.innerHTML = '';
      stage.appendChild(svg);
    }

    function buildModalitiesSVG() {
      resetLayers();
      const W = 720;
      const H = 370;
      const dotR = 9.5;
      const hubW = 104;
      const hubH = 38;

      // 4 modality hubs at the corners of a balanced rectangle
      const hubPos = {
        visual: { x: 108, y: 74 },
        gaze: { x: 612, y: 74 },
        audio: { x: 108, y: 296 },
        text: { x: 612, y: 296 }
      };

      // Group papers by their sorted modality combination
      const comboGroups = new Map();
      papers.forEach((p, idx) => {
        const mods = paperModalities[idx];
        if (!mods.length) return; // skip papers without V/A/G/T tags in modality view
        const key = [...mods].sort().join('+');
        if (!comboGroups.has(key)) comboGroups.set(key, { mods: [...mods].sort(), items: [] });
        comboGroups.get(key).items.push(idx);
      });

      // Compute clean non-overlapping anchor centers for each modality combination
      const comboAnchors = {
        'visual': { x: 205, y: 126 },
        'gaze': { x: 515, y: 126 },
        'audio': { x: 205, y: 244 },
        'text': { x: 518, y: 254 },
        'gaze+visual': { x: 360, y: 84 },
        'audio+visual': { x: 162, y: 190 },
        'text+visual': { x: 405, y: 186 },
        'audio+text': { x: 360, y: 288 },
        'gaze+text': { x: 556, y: 186 },
        'audio+gaze': { x: 325, y: 186 },
        'audio+text+visual': { x: 286, y: 244 },
        'gaze+text+visual': { x: 468, y: 158 },
        'audio+gaze+visual': { x: 286, y: 140 },
        'audio+gaze+text': { x: 440, y: 236 },
        'audio+gaze+text+visual': { x: 360, y: 185 }
      };

      const nodePos = new Map();
      comboGroups.forEach(({ mods, items: groupIdxs }, key) => {
        let anchor = comboAnchors[key];
        if (!anchor) {
          const sx = mods.reduce((s, m) => s + hubPos[m].x, 0) / mods.length;
          const sy = mods.reduce((s, m) => s + hubPos[m].y, 0) / mods.length;
          anchor = { x: sx, y: sy };
        }
        const pts = packDotsInCircle(groupIdxs.length, anchor.x, anchor.y, dotR);
        groupIdxs.forEach((idx, k) => {
          nodePos.set(idx, pts[k]);
        });
      });

      const svg = svgEl('svg', {
        class: 'rmap-svg',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': 'Multimodal research map connecting papers to Visual, Audio, Gaze, and Text modalities'
      });

      // Layer 1: Subtle quadrant guide frame
      const frame = svgEl('rect', {
        class: 'rmap-mod-frame',
        x: hubPos.visual.x,
        y: hubPos.visual.y,
        width: hubPos.gaze.x - hubPos.visual.x,
        height: hubPos.audio.y - hubPos.visual.y,
        rx: 24
      });
      svg.appendChild(frame);

      // Layer 2: Spokes from each paper dot to each of its modalities
      const spokeLayer = svgEl('g', { class: 'rmap-spokes' });
      nodePos.forEach((pos, idx) => {
        const mods = paperModalities[idx];
        mods.forEach(modId => {
          const hp = hubPos[modId];
          const modMeta = MODALITY_BY_ID.get(modId);
          // Slight gentle curve toward center
          const mx = (pos.x + hp.x) / 2 + (W / 2 - (pos.x + hp.x) / 2) * 0.08;
          const my = (pos.y + hp.y) / 2 + (H / 2 - (pos.y + hp.y) / 2) * 0.08;
          const path = svgEl('path', {
            class: 'rmap-spoke',
            d: `M ${pos.x.toFixed(1)} ${pos.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${hp.x.toFixed(1)} ${hp.y.toFixed(1)}`,
            stroke: modMeta ? modMeta.color : '#8b95a1',
            'data-index': idx,
            'data-mod': modId
          });
          spokeLayer.appendChild(path);
          spokeEls.push({ el: path, idx, mod: modId });
        });
      });
      svg.appendChild(spokeLayer);

      // Layer 3: Modality hubs
      const hubLayer = svgEl('g', { class: 'rmap-hubs' });
      MODALITIES.forEach(mod => {
        const hp = hubPos[mod.id];
        const g = svgEl('g', {
          class: 'rmap-hub',
          transform: `translate(${hp.x}, ${hp.y})`,
          tabindex: '0',
          role: 'button',
          'aria-label': `Filter by ${mod.label} modality (${modalityCounts.get(mod.id) || 0} papers)`,
          'data-mod': mod.id
        });

        g.appendChild(svgEl('rect', {
          class: 'rmap-hub-box',
          x: -hubW / 2,
          y: -hubH / 2,
          width: hubW,
          height: hubH,
          rx: hubH / 2,
          fill: '#ffffff',
          stroke: mod.color,
          'stroke-width': 1.8
        }));

        const titleTxt = svgEl('text', {
          class: 'rmap-hub-title',
          x: 0,
          y: 5,
          fill: mod.color,
          'text-anchor': 'middle'
        });
        titleTxt.textContent = `${mod.label} (${modalityCounts.get(mod.id) || 0})`;
        g.appendChild(titleTxt);

        const trigger = event => {
          event.stopPropagation();
          toggleModality(mod.id);
        };
        g.addEventListener('click', trigger);
        g.addEventListener('keydown', event => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            trigger(event);
          }
        });

        hubLayer.appendChild(g);
        hubEls.set(mod.id, g);
      });
      svg.appendChild(hubLayer);

      // Layer 4: Paper dots (colored by their research track!)
      const dotLayer = svgEl('g', { class: 'rmap-dots' });
      nodePos.forEach((pos, idx) => {
        const p = papers[idx];
        const track = trackById.get(p.theme) || trackList[0];
        const entry = createDotNode(p, idx, pos, track, dotR);
        dotLayer.appendChild(entry.g);
        dotEls.push(entry);
        dotByIdx.set(idx, entry);
      });
      svg.appendChild(dotLayer);

      hoverLabelEl = svgEl('text', {
        class: 'rmap-hover-label',
        'text-anchor': 'middle',
        visibility: 'hidden'
      });
      svg.appendChild(hoverLabelEl);

      svg.addEventListener('click', () => {
        if (state.focusedTheme) toggleThemeFocus(null);
        closePop();
      });

      stage.innerHTML = '';
      stage.appendChild(svg);
    }

    function buildTimelineSVG() {
      resetLayers();
      const W = 760;
      const H = 310;
      const dotR = 9;
      const leftPad = 258;
      const rightPad = 56;
      const topPad = 42;
      const rowHeight = 76;

      const years = [...new Set(papers.map(getYear))].sort((a, b) => a - b);
      const minYear = years[0] || 2024;
      const maxYear = years[years.length - 1] || 2026;
      const yearSpan = Math.max(1, maxYear - minYear);
      const usableW = W - leftPad - rightPad;

      const xForYear = y => leftPad + ((y - minYear) / yearSpan) * usableW;

      const svg = svgEl('svg', {
        class: 'rmap-svg',
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': 'Chronological timeline of research papers grouped by theme'
      });

      const gridLayer = svgEl('g', { class: 'rmap-grid' });
      years.forEach(yr => {
        const x = xForYear(yr);
        gridLayer.appendChild(svgEl('line', {
          class: 'rmap-year-line',
          x1: x, y1: topPad - 12,
          x2: x, y2: topPad + trackList.length * rowHeight - 24
        }));
        const txt = svgEl('text', {
          class: 'rmap-year-label',
          x,
          y: topPad + trackList.length * rowHeight - 2,
          'text-anchor': 'middle'
        });
        txt.textContent = String(yr);
        gridLayer.appendChild(txt);
      });
      svg.appendChild(gridLayer);

      const laneLayer = svgEl('g', { class: 'rmap-lanes' });
      trackList.forEach((track, rowIdx) => {
        const cy = topPad + rowIdx * rowHeight + 24;

        const laneLine = svgEl('line', {
          class: 'rmap-lane-line',
          x1: leftPad - 12, y1: cy,
          x2: W - rightPad + 12, y2: cy,
          stroke: track.haloStroke,
          'data-theme': track.id
        });
        laneLayer.appendChild(laneLine);
        haloEls.set(track.id, laneLine);

        const label = svgEl('text', {
          class: 'rmap-theme-label rmap-theme-label--timeline',
          x: leftPad - 22,
          y: cy + 5,
          fill: track.color,
          'text-anchor': 'end',
          'data-theme': track.id
        });
        label.textContent = track.title;
        label.addEventListener('click', event => {
          event.stopPropagation();
          toggleThemeFocus(track.id);
        });
        laneLayer.appendChild(label);
        labelEls.set(track.id, label);
      });
      svg.appendChild(laneLayer);

      const buckets = new Map();
      papers.forEach((p, idx) => {
        const tid = trackById.has(p.theme) ? p.theme : trackList[0].id;
        const yr = getYear(p);
        const key = `${tid}|${yr}`;
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push(idx);
      });

      const nodePos = new Array(papers.length);
      trackList.forEach((track, rowIdx) => {
        const cy = topPad + rowIdx * rowHeight + 24;
        years.forEach(yr => {
          const list = buckets.get(`${track.id}|${yr}`) || [];
          const baseX = xForYear(yr);
          const count = list.length;
          list.forEach((idx, k) => {
            const offset = k - (count - 1) / 2;
            const spreadX = count > 1 ? offset * 22 : 0;
            const spreadY = count > 2 ? (k % 2 === 0 ? -9 : 9) : 0;
            nodePos[idx] = { x: baseX + spreadX, y: cy + spreadY };
          });
        });
      });

      const linkLayer = svgEl('g', { class: 'rmap-links' });
      linkEls = links.map(e => {
        const pa = nodePos[e.source];
        const pb = nodePos[e.target];
        const mx = (pa.x + pb.x) / 2;
        const my = (pa.y + pb.y) / 2 - 18;
        const path = svgEl('path', {
          class: 'rmap-link',
          d: `M ${pa.x.toFixed(1)} ${pa.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${pb.x.toFixed(1)} ${pb.y.toFixed(1)}`,
          'data-source': e.source,
          'data-target': e.target
        });
        linkLayer.appendChild(path);
        return path;
      });
      svg.appendChild(linkLayer);

      const dotLayer = svgEl('g', { class: 'rmap-dots' });
      papers.forEach((p, idx) => {
        const pos = nodePos[idx];
        const track = trackById.get(p.theme) || trackList[0];
        const entry = createDotNode(p, idx, pos, track, dotR);
        dotLayer.appendChild(entry.g);
        dotEls.push(entry);
        dotByIdx.set(idx, entry);
      });
      svg.appendChild(dotLayer);

      hoverLabelEl = svgEl('text', {
        class: 'rmap-hover-label',
        'text-anchor': 'middle',
        visibility: 'hidden'
      });
      svg.appendChild(hoverLabelEl);

      svg.addEventListener('click', () => {
        if (state.focusedTheme) toggleThemeFocus(null);
        closePop();
      });

      stage.innerHTML = '';
      stage.appendChild(svg);
    }

    function createDotNode(p, idx, pos, track, dotR) {
      const preprint = isPreprint(p);
      const g = svgEl('g', {
        class: 'rmap-dot-wrap',
        transform: `translate(${pos.x.toFixed(1)}, ${pos.y.toFixed(1)})`,
        tabindex: '0',
        role: 'button',
        'aria-label': `${p.title} (${p.tag || ''})`,
        'data-index': idx,
        'data-theme': track.id
      });

      const c = svgEl('circle', {
        class: `rmap-dot${preprint ? ' rmap-dot--preprint' : ''}`,
        r: dotR,
        fill: preprint ? '#ffffff' : track.color,
        stroke: track.color,
        'stroke-width': preprint ? 2.6 : 1.5
      });
      g.appendChild(c);

      bindDotEvents(g, idx);
      return { g, pos, theme: track.id, idx };
    }

    function bindDotEvents(g, idx) {
      g.addEventListener('mouseenter', () => {
        state.hoveredIndex = idx;
        applyVisualState();
      });
      g.addEventListener('mouseleave', () => {
        state.hoveredIndex = null;
        applyVisualState();
      });
      g.addEventListener('focus', () => {
        state.hoveredIndex = idx;
        applyVisualState();
      });
      g.addEventListener('blur', () => {
        state.hoveredIndex = null;
        applyVisualState();
      });
      g.addEventListener('click', event => {
        event.stopPropagation();
        openPop(idx);
      });
      g.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          openPop(idx);
        }
      });
    }

    function applyVisualState() {
      const hovered = state.hoveredIndex;
      const focused = state.focusedTheme;
      const hasModFilter = state.selectedModalities.size > 0;
      const activeIdx = hovered !== null ? hovered : state.selectedIndex;

      if (activeIdx !== null && dotByIdx.has(activeIdx)) {
        const rel = neighbors.get(activeIdx) || new Set();
        const activeMods = new Set(paperModalities[activeIdx] || []);

        dotEls.forEach(({ g, idx }) => {
          const isHot = idx === activeIdx;
          const isRel = state.view !== 'modalities' && rel.has(idx);
          g.classList.toggle('rmap-hot', isHot);
          g.classList.toggle('rmap-related', isRel);
          g.classList.toggle('rmap-dim', !isHot && !isRel);
        });

        linkEls.forEach(el => {
          const s = Number(el.dataset.source);
          const t = Number(el.dataset.target);
          el.classList.toggle('rmap-link--show', s === activeIdx || t === activeIdx);
        });

        spokeEls.forEach(({ el, idx }) => {
          const isHot = idx === activeIdx;
          el.classList.toggle('rmap-spoke--hot', isHot);
          el.classList.toggle('rmap-dim', !isHot);
        });

        hubEls.forEach((el, modId) => {
          const isUsed = activeMods.has(modId);
          el.classList.toggle('rmap-hub--active', isUsed);
          el.classList.toggle('rmap-dim', !isUsed);
        });

        bandEls.forEach(el => el.classList.add('rmap-dim'));
        haloEls.forEach(el => el.classList.remove('rmap-dim', 'rmap-held'));
        labelEls.forEach(el => el.classList.remove('rmap-dim'));

        if (hoverLabelEl) {
          const entry = dotByIdx.get(activeIdx);
          const pos = entry.pos;
          const paper = papers[activeIdx];
          const clampedX = Math.max(120, Math.min(600, pos.x));
          const labelY = pos.y < 52 ? pos.y + 26 : pos.y - 18;
          hoverLabelEl.setAttribute('x', clampedX.toFixed(1));
          hoverLabelEl.setAttribute('y', labelY.toFixed(1));
          hoverLabelEl.setAttribute('visibility', 'visible');
          hoverLabelEl.textContent = shortTitle(paper.title);
        }
        return;
      }

      if (hoverLabelEl) {
        hoverLabelEl.setAttribute('visibility', 'hidden');
      }
      linkEls.forEach(el => el.classList.remove('rmap-link--show'));

      if (focused || hasModFilter) {
        dotEls.forEach(({ g, idx }) => {
          const match = matchesActiveFilters(idx);
          g.classList.remove('rmap-hot', 'rmap-related');
          g.classList.toggle('rmap-dim', !match);
        });

        spokeEls.forEach(({ el, idx, mod }) => {
          const match = matchesActiveFilters(idx);
          const hotSpoke = match && (!hasModFilter || state.selectedModalities.has(mod));
          el.classList.toggle('rmap-spoke--hot', hotSpoke);
          el.classList.toggle('rmap-dim', !match);
        });

        hubEls.forEach((el, modId) => {
          const isSelected = state.selectedModalities.has(modId);
          el.classList.toggle('rmap-hub--active', isSelected);
          el.classList.toggle('rmap-dim', hasModFilter && !isSelected);
        });

        bandEls.forEach(el => {
          if (focused) {
            const themes = (el.dataset.themes || '').split(' ');
            el.classList.toggle('rmap-dim', !themes.includes(focused));
          } else {
            el.classList.add('rmap-dim');
          }
        });

        haloEls.forEach((el, tid) => {
          el.classList.toggle('rmap-dim', Boolean(focused && tid !== focused));
          el.classList.toggle('rmap-held', Boolean(focused && tid === focused));
        });
        labelEls.forEach((el, tid) => {
          el.classList.toggle('rmap-dim', Boolean(focused && tid !== focused));
        });
        return;
      }

      // Default rest state
      dotEls.forEach(({ g }) => g.classList.remove('rmap-hot', 'rmap-related', 'rmap-dim'));
      spokeEls.forEach(({ el }) => el.classList.remove('rmap-spoke--hot', 'rmap-dim'));
      hubEls.forEach(el => el.classList.remove('rmap-hub--active', 'rmap-dim'));
      bandEls.forEach(el => el.classList.remove('rmap-dim'));
      haloEls.forEach(el => el.classList.remove('rmap-dim', 'rmap-held'));
      labelEls.forEach(el => el.classList.remove('rmap-dim'));
    }

    function toggleThemeFocus(themeId) {
      state.focusedTheme = state.focusedTheme === themeId ? null : themeId;
      state.selectedIndex = null;
      closePop(false);
      applyVisualState();
      if (onThemeFocus) onThemeFocus(state.focusedTheme);
    }

    function openPop(idx) {
      const p = papers[idx];
      if (!p) return;
      state.selectedIndex = idx;
      applyVisualState();

      const track = trackById.get(p.theme) || trackList[0];
      const { venue, award } = parseVenue(p);
      const thumb = p.catalogThumb || p.image || '';
      const link = p.link && p.link !== '#' ? p.link : '';
      const extraLinks = Array.isArray(p.links) ? p.links : [];
      const slug = getSlug(p.title);
      const mods = paperModalities[idx] || [];

      const modBadgesHTML = mods.length
        ? `<div class="rmap-pop-mods">${mods.map(id => {
            const m = MODALITY_BY_ID.get(id);
            if (!m) return '';
            return `<span class="rmap-pop-mod-badge" style="--mod-color: ${m.color}; --mod-bg: ${m.bg}; --mod-stroke: ${m.stroke};"><ion-icon name="${m.icon}" aria-hidden="true"></ion-icon>${escapeText(m.label)}</span>`;
          }).join('')}</div>`
        : '';

      const actionLinks = [];
      if (link) {
        actionLinks.push(`<a class="rmap-pop-link" href="${escapeText(link)}" target="_blank" rel="noopener noreferrer">Read paper &nearr;</a>`);
      }
      extraLinks.forEach(item => {
        const u = item.url || item.href;
        if (u) {
          actionLinks.push(`<a class="rmap-pop-link" href="${escapeText(u)}" target="_blank" rel="noopener noreferrer">${escapeText(item.label || 'Link')} &nearr;</a>`);
        }
      });
      if (onOpenCite && !p.comingSoon) {
        actionLinks.push(`<button type="button" class="rmap-pop-link rmap-pop-cite" data-rmap-cite="${escapeText(slug)}">Cite</button>`);
      }

      pop.innerHTML = `
        <button type="button" class="rmap-pop-close" data-rmap-pop-close aria-label="Close paper details">&times;</button>
        <div class="rmap-pop-grid${thumb ? '' : ' rmap-pop-grid--no-thumb'}">
          ${thumb ? `<div class="rmap-pop-thumb"><img src="${escapeText(thumb)}" alt="${escapeText(p.title)}"></div>` : ''}
          <div class="rmap-pop-body">
            <div class="rmap-pop-meta">
              <span class="rmap-pop-theme" style="--track-color: ${track.color}">${escapeText(track.title)}</span>
              ${venue ? `<span class="rmap-pop-venue">${escapeText(venue)}</span>` : ''}
              ${award ? `<span class="rmap-pop-award">${escapeText(award)}</span>` : ''}
            </div>
            <h4 class="rmap-pop-title">${escapeText(p.title)}</h4>
            <p class="rmap-pop-authors">${formatAuthors(p.authors)}</p>
            ${modBadgesHTML}
            ${p.description ? `<p class="rmap-pop-desc">${escapeText(p.description)}</p>` : ''}
            ${actionLinks.length ? `<div class="rmap-pop-actions">${actionLinks.join('')}</div>` : ''}
          </div>
        </div>
      `;

      pop.classList.add('active');
      pop.setAttribute('aria-hidden', 'false');

      const closeBtn = pop.querySelector('[data-rmap-pop-close]');
      if (closeBtn) {
        closeBtn.addEventListener('click', event => {
          event.stopPropagation();
          closePop();
        });
      }

      const citeBtn = pop.querySelector('[data-rmap-cite]');
      if (citeBtn && onOpenCite) {
        citeBtn.addEventListener('click', event => {
          event.stopPropagation();
          onOpenCite(slug, p);
        });
      }
    }

    function closePop(shouldRefresh = true) {
      pop.classList.remove('active');
      pop.setAttribute('aria-hidden', 'true');
      state.selectedIndex = null;
      if (shouldRefresh) applyVisualState();
    }

    function renderCurrentView() {
      if (state.view === 'timeline') {
        buildTimelineSVG();
      } else if (state.view === 'modalities') {
        buildModalitiesSVG();
      } else {
        buildMapSVG();
      }
      modeBtns.forEach(btn => {
        const isActive = btn.dataset.rmapView === state.view;
        btn.classList.toggle('active', isActive);
        btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
      });
      applyVisualState();
    }

    modeBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const nextView = btn.dataset.rmapView;
        if (!nextView || nextView === state.view) return;
        state.view = nextView;
        state.hoveredIndex = null;
        closePop(false);
        renderCurrentView();
      });
    });

    modBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        toggleModality(btn.dataset.rmapMod);
      });
    });

    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && pop.classList.contains('active')) {
        closePop();
      }
    });

    updateFilterPillsUI();
    renderCurrentView();

    return {
      focusTheme(themeId) {
        toggleThemeFocus(themeId);
      },
      getFocusedTheme() {
        return state.focusedTheme;
      }
    };
  }

  global.renderResearchMap = renderResearchMap;
})(window);
