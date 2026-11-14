/**
 * Zone overlay display for the monitor/video wall page.
 * Read-only — fetches zones per camera and renders polygon overlays on each tile.
 * Zone labels are HTML elements (not canvas) so they scale crisply on zoom.
 */

(function () {
  function hexToRgba(hex, alpha) {
    var r = parseInt(hex.slice(1, 3), 16);
    var g = parseInt(hex.slice(3, 5), 16);
    var b = parseInt(hex.slice(5, 7), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
  }

  function drawPolygonsOnCanvas(canvas, zones) {
    var ctx = canvas.getContext('2d');
    var w = canvas.width;
    var h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    zones.forEach(function (zone) {
      var poly = zone.polygon;
      if (!poly || poly.length < 2) return;
      var color = zone.color || '#4f8cff';

      // Line zone (2 points): stroke only, no fill
      if (poly.length === 2) {
        ctx.beginPath();
        ctx.moveTo(poly[0][0] * w, poly[0][1] * h);
        ctx.lineTo(poly[1][0] * w, poly[1][1] * h);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.stroke();
        return;
      }

      // Fill polygon
      ctx.beginPath();
      ctx.moveTo(poly[0][0] * w, poly[0][1] * h);
      for (var i = 1; i < poly.length; i++) {
        ctx.lineTo(poly[i][0] * w, poly[i][1] * h);
      }
      ctx.closePath();
      ctx.fillStyle = hexToRgba(color, 0.15);
      ctx.fill();

      // Border
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    });
  }

  var LABEL_VERTICAL_OFFSET = 6;

  function getZoneTopRight(zone, w, h) {
    var poly = zone.polygon;
    var maxX = -Infinity, minY = Infinity;
    poly.forEach(function (p) {
      if (p[0] * w > maxX) maxX = p[0] * w;
      if (p[1] * h < minY) minY = p[1] * h;
    });
    return { x: maxX, y: minY };
  }

  function createLabelElements(tile, zones) {
    // Remove old labels
    tile.querySelectorAll('.zone-label').forEach(function (el) { el.remove(); });

    zones.forEach(function (zone, idx) {
      var div = document.createElement('div');
      div.className = 'zone-label';
      div.style.backgroundColor = zone.color || '#4f8cff';
      if (zone.zone_type === 'line') {
        // Two-row pill on the line: name + live ↑/↓ counts
        div.dataset.zoneId = zone.id;
        div.textContent = zone.name || 'Line';
        var span = document.createElement('span');
        span.className = 'line-flow-txt';
        span.textContent = '...';
        div.appendChild(span);
      } else {
        div.textContent = zone.name || 'Zone ' + (idx + 1);
      }
      tile.appendChild(div);
    });
  }

  function positionLabels(tile, zones, canvasW, canvasH) {
    var labels = tile.querySelectorAll('.zone-label');
    var canvas = tile.querySelector('.zone-overlay');
    var canvasLeft = parseInt(canvas.style.left) || 0;
    var canvasTop = parseInt(canvas.style.top) || 0;

    labels.forEach(function (label, idx) {
      var zone = zones[idx];
      if (!zone) return;
      var pos = getZoneTopRight(zone, canvasW, canvasH);
      label.style.left = (canvasLeft + pos.x - 4) + 'px';
      label.style.top = (canvasTop + pos.y + 4) + 'px';
    });
  }

  function sizeCanvasToTile(canvas, tile) {
    var img = tile.querySelector('img');
    if (!img) return false;
    var w = img.clientWidth;
    var h = img.clientHeight;
    if (!w || !h) return false;

    // Account for object-fit: contain letterboxing when zoomed
    var isZoomed = tile.classList.contains('zoom');
    if (isZoomed) {
      var imgW = img.naturalWidth || w;
      var imgH = img.naturalHeight || h;
      var imgRatio = imgW / imgH;
      var containerRatio = w / h;
      var visibleW, visibleH, offsetX, offsetY;

      if (imgRatio > containerRatio) {
        visibleW = w;
        visibleH = w / imgRatio;
        offsetX = 0;
        offsetY = (h - visibleH) / 2;
      } else {
        visibleH = h;
        visibleW = h * imgRatio;
        offsetX = (w - visibleW) / 2;
        offsetY = 0;
      }

      canvas.width = Math.round(visibleW);
      canvas.height = Math.round(visibleH);
      canvas.style.left = Math.round(offsetX) + 'px';
      canvas.style.top = Math.round(offsetY) + 'px';
    } else {
      canvas.width = w;
      canvas.height = h;
      canvas.style.left = '0px';
      canvas.style.top = '0px';
    }
    return true;
  }

  function init() {
    var tiles = document.querySelectorAll('.tile[data-cam-id]');
    tiles.forEach(function (tile) {
      var camId = tile.dataset.camId;
      var canvas = tile.querySelector('.zone-overlay');
      if (!canvas) return;

      fetch('/api/zones/' + camId)
        .then(function (r) { return r.json(); })
        .then(function (data) {
          var zones = data.zones || [];
          if (zones.length === 0) return;

          createLabelElements(tile, zones);

          // ── Line-flow panel (left side of the stream) ──
          // Sits inside the visible image rect, so it rescales with tile
          // zoom / resize the same way the zone overlay does.
          var lineZones = zones.filter(z => z.zone_type === 'line');
          var flowData = {};
          var panel = null, panelRows = null;

          function buildFlowPanel() {
            panel = document.createElement('div');
            panel.className = 'tile-flow';
            var title = document.createElement('div');
            title.className = 'tf-title';
            title.textContent = 'Line flow · today';
            panelRows = document.createElement('div');
            panelRows.className = 'tf-rows';
            panel.appendChild(title);
            panel.appendChild(panelRows);
            tile.appendChild(panel);
          }

          function refreshFlowText() {
            if (!panelRows) return;
            panelRows.textContent = '';
            lineZones.forEach(z => {
              var f = flowData[z.id];
              var nameRow = document.createElement('div');
              nameRow.className = 'tf-name';
              nameRow.textContent = z.name || 'Line';
              var numRow = document.createElement('div');
              numRow.className = 'tf-nums';
              var up = document.createElement('span');
              up.className = 'tf-in';
              up.textContent = '↑ ' + (f ? f.in : '...');
              var dn = document.createElement('span');
              dn.className = 'tf-out';
              dn.textContent = '↓ ' + (f ? f.out : '...');
              var net = document.createElement('span');
              net.className = 'tf-net';
              net.textContent = f ? ('net ' + (f.in - f.out)) : '';
              numRow.appendChild(up);
              numRow.appendChild(dn);
              numRow.appendChild(net);
              panelRows.appendChild(nameRow);
              panelRows.appendChild(numRow);
            });

            // Update the pill badges on the line labels too
            document.querySelectorAll('.zone-label[data-zone-id]').forEach(el => {
              var fb = flowData[el.dataset.zoneId];
              var span = el.querySelector('.line-flow-txt');
              if (span) span.textContent = fb ? ('↑ ' + fb.in + '  ↓ ' + fb.out) : '...';
            });

            console.log('[flow][monitor] RENDER panelRows=' + (panelRows ? 'set' : 'MISSING') +
              ' labels=' + document.querySelectorAll('.zone-label[data-zone-id]').length +
              ' data=' + JSON.stringify(flowData));
          }

          async function pollFlow() {
            for (const z of lineZones) {
              const url = '/api/analysis/entry-exit?today=1&cam_id=' + camId + '&zone_id=' + z.id;
              try {
                const resp = await fetch(url);
                if (resp.ok) {
                  const d = await resp.json();
                  console.log('[flow][monitor] cam=' + camId + ' zone=' + z.id + ' url=' + url + ' ->', JSON.stringify(d));
                  flowData[z.id] = { in: d.entries, out: d.exits };
                } else {
                  const body = await resp.text().catch(() => '');
                  console.warn('[flow][monitor] HTTP ' + resp.status + ' url=' + url + ' body=' + body.slice(0, 200));
                }
              } catch (e) {
                console.warn('[flow][monitor] fetch error url=' + url, e);
              }
            }
            console.log('[flow][monitor] flowData=' + JSON.stringify(flowData));
            refreshFlowText();
          }

          if (lineZones.length) {
            buildFlowPanel();
            refreshFlowText();
            pollFlow();
            setInterval(pollFlow, 7000);
          }

          function render() {
            if (sizeCanvasToTile(canvas, tile)) {
              drawPolygonsOnCanvas(canvas, zones);
              positionLabels(tile, zones, canvas.width, canvas.height);
            }
          }

          render();
          window.addEventListener('resize', render);

          // Re-render when zoom class changes
          var observer = new MutationObserver(function (mutations) {
            mutations.forEach(function (mutation) {
              if (mutation.attributeName === 'class') {
                render();
              }
            });
          });
          observer.observe(tile, { attributes: true, attributeFilter: ['class'] });

          // Also render when image loads (handles async image loading)
          var img = tile.querySelector('img');
          if (img) {
            img.addEventListener('load', render);
            if (img.complete) {
              render();
            }
          }
        })
        .catch(function () {});
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
