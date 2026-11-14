/**
 * Zone overlay and drawing for the dedicated camera page (static frame).
 * Zone labels are HTML elements (not canvas) so they scale crisply on resize.
 */

(function () {
  let zones = [];
  let drawingMode = false;
  let currentPoints = [];
  let drawingKind = 'area';    // 'area' (polygon) or 'line' (2-point counter)
  let pendingLineName = '';    // name typed in the line modal
  let lineFlow = {};           // zone_id -> {in, out} — today's counts per line

  const frame = document.getElementById('camera-frame');
  const overlayCanvas = document.getElementById('zone-overlay');
  const overlayCtx = overlayCanvas.getContext('2d');
  const drawCanvas = document.getElementById('zone-drawing');
  const drawCtx = drawCanvas.getContext('2d');
  const zoneList = document.getElementById('zone-list');
  const toggleBtn = document.getElementById('zone-toggle');
  const cameraView = document.getElementById('camera-view');

  // ── Canvas sizing ───────────────────────────────────────────────────────

  function setCanvasRect(x, y, w, h) {
    [overlayCanvas, drawCanvas].forEach(function (c) {
      c.width = w;
      c.height = h;
      c.style.width = w + 'px';
      c.style.height = h + 'px';
      c.style.left = x + 'px';
      c.style.top = y + 'px';
    });
    drawOverlay();
  }

  function resizeCanvases() {
    const rect = frame.getBoundingClientRect();
    const containerW = rect.width;
    const containerH = rect.height;
    if (!containerW || !containerH) return;

    const imgW = frame.naturalWidth || frame.width;
    const imgH = frame.naturalHeight || frame.height;

    if (!imgW || !imgH) {
      setCanvasRect(0, 0, containerW, containerH);
      return;
    }

    // Calculate actual visible image bounds (accounting for object-fit: contain)
    const imgRatio = imgW / imgH;
    const containerRatio = containerW / containerH;

    let visibleW, visibleH, offsetX, offsetY;
    if (imgRatio > containerRatio) {
      visibleW = containerW;
      visibleH = containerW / imgRatio;
      offsetX = 0;
      offsetY = (containerH - visibleH) / 2;
    } else {
      visibleH = containerH;
      visibleW = containerH * imgRatio;
      offsetX = (containerW - visibleW) / 2;
      offsetY = 0;
    }

    setCanvasRect(Math.round(offsetX), Math.round(offsetY), Math.round(visibleW), Math.round(visibleH));
  }

  // ── Zone overlay ────────────────────────────────────────────────────────

  function drawOverlay() {
    const w = overlayCanvas.width;
    const h = overlayCanvas.height;
    overlayCtx.clearRect(0, 0, w, h);

    zones.forEach((zone) => {
      const poly = zone.polygon;
      if (!poly || poly.length < 2) return;
      const color = zone.color || '#4f8cff';

      // Line zone (2 points): stroke only, no fill
      if (poly.length === 2) {
        overlayCtx.beginPath();
        overlayCtx.moveTo(poly[0][0] * w, poly[0][1] * h);
        overlayCtx.lineTo(poly[1][0] * w, poly[1][1] * h);
        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = 3;
        overlayCtx.stroke();
        return;
      }

      // Fill polygon
      overlayCtx.beginPath();
      overlayCtx.moveTo(poly[0][0] * w, poly[0][1] * h);
      for (let i = 1; i < poly.length; i++) {
        overlayCtx.lineTo(poly[i][0] * w, poly[i][1] * h);
      }
      overlayCtx.closePath();
      overlayCtx.fillStyle = hexToRgba(color, 0.15);
      overlayCtx.fill();

      // Border
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 2;
      overlayCtx.stroke();
    });

    updateLabels();
  }

  function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
  }

  // ── HTML zone labels ───────────────────────────────────────────────────

  const LABEL_VERTICAL_OFFSET = 6;

  function updateLabels() {
    // Remove old labels
    cameraView.querySelectorAll('.zone-label').forEach(el => el.remove());

    const w = overlayCanvas.width;
    const h = overlayCanvas.height;
    if (!w || !h) return;

    zones.forEach((zone, idx) => {
      const poly = zone.polygon;
      if (!poly || poly.length < 2) return;

      let labelX, labelY;
      if (poly.length === 2) {
        // Line zone: label at midpoint
        labelX = ((poly[0][0] + poly[1][0]) / 2) * w;
        labelY = ((poly[0][1] + poly[1][1]) / 2) * h;
      } else {
        // Area zone: top-right of bounding box
        let maxX = -Infinity, minY = Infinity;
        poly.forEach(p => {
          if (p[0] * w > maxX) maxX = p[0] * w;
          if (p[1] * h < minY) minY = p[1] * h;
        });
        labelX = maxX;
        labelY = minY;
      }

      const div = document.createElement('div');
      div.className = 'zone-label';
      div.style.backgroundColor = zone.color || '#4f8cff';

      if (zone.zone_type === 'line') {
        // Two-row pill: name on top, live ↑/↓ counts below
        div.dataset.zoneId = zone.id;
        div.textContent = zone.name || 'Line';
        const flowEl = document.createElement('span');
        flowEl.className = 'line-flow-txt';
        flowEl.textContent = formatFlow(lineFlow[zone.id]);
        div.appendChild(flowEl);
      } else {
        div.textContent = zone.name || 'Zone ' + (idx + 1);
      }

      // Position relative to the overlay canvas
      const canvasLeft = parseInt(overlayCanvas.style.left) || 0;
      const canvasTop = parseInt(overlayCanvas.style.top) || 0;
      div.style.left = (canvasLeft + labelX - 4) + 'px';
      div.style.top = (canvasTop + labelY + 4) + 'px';

      cameraView.appendChild(div);
    });
  }

  // ── Zone list sidebar ───────────────────────────────────────────────────

  function renderZoneList() {
    zoneList.innerHTML = '';
    if (zones.length === 0) {
      zoneList.innerHTML = '<p class="zone-empty">No zones yet. Click "+ Zone" to draw one.</p>';
      return;
    }
    zones.forEach((zone, idx) => {
      const div = document.createElement('div');
      div.className = 'zone-item';
      div.innerHTML =
        '<span class="zone-badge" style="background:' + (zone.color || '#4f8cff') + '">' + (idx + 1) + '</span>' +
        '<span class="zone-name">' + escapeHtml(zone.name) +
        (zone.zone_type === 'line' ? '<em class="zone-type-tag">counting</em>' : '') +
        '</span>' +
        '<button class="zone-delete-btn" data-id="' + zone.id + '">&times;</button>';
      zoneList.appendChild(div);
    });

    zoneList.querySelectorAll('.zone-delete-btn').forEach(btn => {
      btn.onclick = function () { deleteZone(parseInt(btn.dataset.id)); };
    });
  }

  function escapeHtml(s) {
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  }

  // ── Zone drawing ────────────────────────────────────────────────────────

  // ── Line modal ───────────────────────────────────────────────────────────

  window.openLineModal = function () {
    if (drawingMode) stopDrawing();
    document.getElementById('line-modal').style.display = 'flex';
  };

  window.closeLineModal = function () {
    document.getElementById('line-modal').style.display = 'none';
  };

  window.startLineDrawing = function () {
    var input = document.getElementById('line-name-input');
    pendingLineName = (input.value || '').trim() || 'Entrance';
    closeLineModal();
    startDrawing('line');
  };

  window.toggleDrawing = function () {
    if (drawingMode) {
      stopDrawing();
    } else {
      startDrawing();
    }
  };

  function startDrawing(kind) {
    drawingKind = kind || 'area';
    drawingMode = true;
    currentPoints = [];
    toggleBtn.textContent = 'Cancel';
    toggleBtn.classList.add('active');
    drawCanvas.style.display = 'block';
    drawCanvas.addEventListener('click', onDrawClick);
    drawCanvas.addEventListener('dblclick', onDrawDblClick);
    document.addEventListener('keydown', onEscape);
    if (drawingKind === 'line') {
      showToast('Click the START of the line, then the END. Esc to cancel.');
    } else {
      showToast('Click to add points. Double-click to finish. Esc to cancel.');
    }
  }

  function stopDrawing() {
    drawingMode = false;
    currentPoints = [];
    drawingKind = 'area';
    pendingLineName = '';
    toggleBtn.textContent = '+ Zone';
    toggleBtn.classList.remove('active');
    drawCanvas.style.display = 'none';
    drawCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCanvas.removeEventListener('click', onDrawClick);
    drawCanvas.removeEventListener('dblclick', onDrawDblClick);
    document.removeEventListener('keydown', onEscape);
  }

  function onDrawClick(e) {
    e.stopPropagation();
    var rect = drawCanvas.getBoundingClientRect();
    var x = (e.clientX - rect.left) / rect.width;
    var y = (e.clientY - rect.top) / rect.height;
    currentPoints.push([x, y]);
    drawPreview();
    // A line is exactly 2 points — finish immediately, no double-click needed
    if (drawingKind === 'line' && currentPoints.length >= 2) {
      finishDrawing();
    }
  }

  function onDrawDblClick(e) {
    e.stopPropagation();
    e.preventDefault();
    if (drawingKind === 'line') return;   // lines finish on the 2nd click
    if (currentPoints.length >= 3) {
      finishDrawing();
    }
  }

  function onEscape(e) {
    if (e.key === 'Escape' && drawingMode) {
      stopDrawing();
    }
  }

  function drawPreview() {
    var w = drawCanvas.width;
    var h = drawCanvas.height;
    drawCtx.clearRect(0, 0, w, h);

    // Draw polygon lines (green preview for lines, blue for areas)
    if (currentPoints.length >= 2) {
      drawCtx.beginPath();
      drawCtx.moveTo(currentPoints[0][0] * w, currentPoints[0][1] * h);
      for (var i = 1; i < currentPoints.length; i++) {
        drawCtx.lineTo(currentPoints[i][0] * w, currentPoints[i][1] * h);
      }
      drawCtx.strokeStyle = drawingKind === 'line' ? '#22c55e' : '#4f8cff';
      drawCtx.lineWidth = drawingKind === 'line' ? 3 : 2;
      drawCtx.stroke();
    }

    // Draw points
    currentPoints.forEach(function (p) {
      drawCtx.beginPath();
      drawCtx.arc(p[0] * w, p[1] * h, 5, 0, Math.PI * 2);
      drawCtx.fillStyle = drawingKind === 'line' ? '#22c55e' : '#4f8cff';
      drawCtx.fill();
    });
  }

  async function finishDrawing() {
    // Detach listeners immediately so extra clicks can't double-submit
    drawCanvas.removeEventListener('click', onDrawClick);
    drawCanvas.removeEventListener('dblclick', onDrawDblClick);

    var isLine = drawingKind === 'line';
    var zoneName;
    if (isLine) {
      zoneName = pendingLineName;
    } else {
      zoneName = prompt('Zone name:', 'Zone ' + (zones.length + 1));
      if (!zoneName) {
        stopDrawing();
        return;
      }
    }

    try {
      var resp = await fetch('/api/zones/' + CAM_ID, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: zoneName,
          polygon: currentPoints,
          zone_type: isLine ? 'line' : 'area',
          zone_kind: isLine ? 'entry' : 'general',
          color: isLine ? '#22c55e' : '#4f8cff'
        })
      });

      if (resp.ok) {
        showToast(isLine
          ? 'Line "' + zoneName + '" created — counts update within ~30s'
          : 'Zone "' + zoneName + '" created');
        await loadZones();
      } else {
        var err = await resp.json();
        showToast('Error: ' + (err.detail || 'Failed to create zone'));
      }
    } catch (e) {
      showToast('Network error');
    }

    stopDrawing();
  }

  // ── Zone deletion ───────────────────────────────────────────────────────

  async function deleteZone(zoneId) {
    if (!confirm('Delete this zone?')) return;

    try {
      var resp = await fetch('/api/zones/' + zoneId, { method: 'DELETE' });
      if (resp.ok) {
        showToast('Zone deleted');
        await loadZones();
      } else {
        showToast('Failed to delete zone');
      }
    } catch (e) {
      showToast('Network error');
    }
  }

  // ── Data loading ────────────────────────────────────────────────────────

  async function loadZones() {
    try {
      var resp = await fetch('/api/zones/' + CAM_ID);
      if (resp.ok) {
        var data = await resp.json();
        zones = data.zones || [];
      }
    } catch (e) {
      // keep existing zones
    }
    drawOverlay();
    renderZoneList();
  }

  // ── Toast ───────────────────────────────────────────────────────────────

  function showToast(msg) {
    var toast = document.getElementById('zone-toast');
    if (!toast) {
      toast = document.createElement('div');
      toast.id = 'zone-toast';
      toast.style.cssText = 'position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#1a2030;color:#e8eaed;padding:10px 20px;border-radius:8px;border:1px solid #2a3a5a;z-index:1000;font-size:14px;';
      document.body.appendChild(toast);
    }
    toast.textContent = msg;
    toast.style.display = 'block';
    setTimeout(function () { toast.style.display = 'none'; }, 3000);
  }

  // ── Line flow counter (today, polled) ──────────────────────────────────────

  function formatFlow(f) {
    if (!f) return '...';                        // waiting for first fetch
    return '↑ ' + f.in + ' in · ↓ ' + f.out + ' out';
  }

  async function loadLineFlow() {
    const lineZones = zones.filter(z => z.zone_type === 'line');
    const card = document.getElementById('line-flow-card');
    const rowsEl = document.getElementById('lfc-rows');
    if (card) card.style.display = lineZones.length ? 'block' : 'none';
    if (!lineZones.length || !rowsEl) return;

    // One sidebar row per line — each row shows that line's own counts
    rowsEl.innerHTML = '';
    for (const z of lineZones) {
      const url = '/api/analysis/entry-exit?today=1&cam_id=' + CAM_ID + '&zone_id=' + z.id;
      try {
        const resp = await fetch(url);
        if (resp.ok) {
          const d = await resp.json();
          console.log('[flow][camera] cam=' + CAM_ID + ' zone=' + z.id + ' url=' + url + ' ->', JSON.stringify(d));
          lineFlow[z.id] = { in: d.entries, out: d.exits };
        } else {
          const body = await resp.text().catch(() => '');
          console.warn('[flow][camera] HTTP ' + resp.status + ' url=' + url + ' body=' + body.slice(0, 200));
        }
      } catch (e) {
        console.warn('[flow][camera] fetch error url=' + url, e);
      }

      const f = lineFlow[z.id];
      const row = document.createElement('div');
      row.className = 'lfc-row';
      row.innerHTML =
        '<span class="lfc-name">' + escapeHtml(z.name || 'Line') + '</span>' +
        '<span class="lfc-in">↑ ' + (f ? f.in : '...') + '</span>' +
        '<span class="lfc-out">↓ ' + (f ? f.out : '...') + '</span>';
      rowsEl.appendChild(row);
    }

    // Update the pill badges over the video (one per line)
    document.querySelectorAll('.zone-label[data-zone-id]').forEach(el => {
      const span = el.querySelector('.line-flow-txt');
      if (span) span.textContent = formatFlow(lineFlow[el.dataset.zoneId]);
    });
  }

  // ── Init ────────────────────────────────────────────────────────────────

  frame.addEventListener('load', resizeCanvases);
  window.addEventListener('resize', resizeCanvases);

  zones = INITIAL_ZONES;
  loadLineFlow();                    // first load of today's counters
  setInterval(loadLineFlow, 7000);   // stay live while the page is open

  // Wait for image to be ready
  if (frame.complete) {
    resizeCanvases();
  }

  drawOverlay();
  renderZoneList();
})();
