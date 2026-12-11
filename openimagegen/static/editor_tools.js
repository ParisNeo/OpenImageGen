
'use strict';

// OpenImageGen Editor — painting tools, view rendering, pan/zoom, pointer IO.
// Binds to #stage canvas. Painting writes into the active layer's context (or
// the AI mask canvas when mask mode is active). Handles brush/eraser/airbrush/
// fill/line/rect/ellipse/gradient/picker/select/lasso/move/crop/hand/blur/
// smudge/clone/text tools with symmetry support.

(() => {
  const stage = document.getElementById('stage');
  // The paint/draw surface is the <canvas id="view">; #checker is only the
  // CSS transparency backdrop behind it. Previously this pointed at the div,
  // so draw() called div.getContext() → "view.getContext is not a function".
  const view = document.getElementById('view');
  const stageWrap = document.getElementById('stage-wrap');
  const contextbar = document.getElementById('contextbar');

  let editor = null;
  let viewCtx = null;
  const dpr = window.devicePixelRatio || 1;

  const state = {
    tool: 'brush',
    size: 24,
    opacity: 1,
    hardness: 1,
    flow: 0.18,           // airbrush flow multiplier
    fillTol: 24,
    wandTol: 24,
    fg: '#10b981',
    bg: '#ffffff',
    maskMode: false,
    showMask: true,
    symmetry: 'off',      // off | vertical | horizontal | quad
    drawing: false,
    panning: false,
    moving: null,
    last: null,
    start: null,
    spaceDown: false,
    shapeFill: false,
    gradType: 'linear',
    selection: null,
    cropRect: null,
    lassoPoints: null,    // freehand lasso polygon points [{x,y}]
    wandRegion: null,     // magic-wand selection {mask,w,h,bbox,canvas}
    cloneSource: null,    // {x,y} set by alt-click
    cloneAnchor: null,    // {x,y} where the active stroke began
    cloneSnapshot: null,  // pixel snapshot captured at stroke start
    cloneCurrentSource: null, // {x,y} live source that tracks the destination
    textEditing: null,    // live text overlay state, created by ensureTextState()
  };
  window.EditorState = state;

  function setEditor(ed) {
    editor = ed;
    editor.on('change', draw);
    editor.on('selection', draw);
  }

  // ---- Coordinate transforms ----
  function fitZoom() {
    if (!editor) return 1;
    const availW = Math.max(100, stageWrap.clientWidth - 60);
    const availH = Math.max(100, stageWrap.clientHeight - 60);
    return Math.min(availW / editor.width, availH / editor.height, 4);
  }

  function centerPan() {
    if (!editor) return;
    const dispW = editor.width * editor.zoom;
    const dispH = editor.height * editor.zoom;
    editor.panX = (stageWrap.clientWidth - dispW) / 2;
    editor.panY = (stageWrap.clientHeight - dispH) / 2;
  }

  function applyStageLayout() {
    if (!editor) return;
    const w = editor.width * editor.zoom;
    const h = editor.height * editor.zoom;
    stage.style.width = w + 'px';
    stage.style.height = h + 'px';
    stage.style.left = editor.panX + 'px';
    stage.style.top = editor.panY + 'px';
    view.style.width = w + 'px';
    view.style.height = h + 'px';
  }

  function toImage(clientX, clientY) {
    const rect = stage.getBoundingClientRect();
    return {
      x: (clientX - rect.left) / editor.zoom,
      y: (clientY - rect.top) / editor.zoom,
    };
  }

  // ---- Rendering ----
  function draw() {
    if (!editor) return;
    // A new document (new canvas / opened image / resize) invalidates any
    // selection measured against the previous geometry — otherwise a stale
    // bbox keeps clipping edits in the new, differently-sized document.
    const docKey = editor.width + '×' + editor.height;
    if (state.docKey !== docKey) {
      if (state.docKey !== undefined) {
        state.selection = null;
        state.wandRegion = null;
        state.lassoPoints = null;
      }
      state.docKey = docKey;
    }
    const cssW = editor.width * editor.zoom;
    const cssH = editor.height * editor.zoom;
    const bw = Math.round(cssW * dpr);
    const bh = Math.round(cssH * dpr);
    if (view.width !== bw || view.height !== bh) {
      view.width = bw;
      view.height = bh;
    }
    viewCtx = view.getContext('2d');
    viewCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    viewCtx.clearRect(0, 0, cssW, cssH);
    viewCtx.imageSmoothingEnabled = editor.zoom < 0.9;
    viewCtx.drawImage(editor.compositeFull(), 0, 0, cssW, cssH);

    const z = editor.zoom;
    if (state.maskMode && state.showMask && editor.maskCanvas) {
      viewCtx.save();
      viewCtx.globalAlpha = 0.42;
      const tint = document.createElement('canvas');
      tint.width = bw;
      tint.height = bh;
      const tctx = tint.getContext('2d');
      tctx.imageSmoothingEnabled = false;
      tctx.drawImage(editor.maskCanvas, 0, 0, bw, bh);
      tctx.globalCompositeOperation = 'source-in';
      tctx.fillStyle = '#ff2d55';
      tctx.fillRect(0, 0, bw, bh);
      viewCtx.drawImage(tint, 0, 0);
      viewCtx.restore();
    }

    if (state.wandRegion && state.wandRegion.canvas) {
      viewCtx.save();
      viewCtx.globalAlpha = 0.34;
      viewCtx.drawImage(state.wandRegion.canvas, 0, 0, cssW, cssH);
      viewCtx.restore();
    }
    if (state.lassoPoints && state.lassoPoints.length > 1) {
      drawLassoPath(viewCtx, state.lassoPoints, z);
    } else if (state.selection) {
      drawSelection(viewCtx, state.selection, z, { region: !!state.wandRegion });
    }
    if (state.cropRect) drawCropOverlay(viewCtx, state.cropRect, z, cssW, cssH);
    if (state.symmetry !== 'off') drawSymmetryGuides(viewCtx, z, cssW, cssH);
    if (state.tool === 'clone' && state.cloneSource) drawCloneSource(viewCtx, z);
    applyStageLayout();
    updateCursor();
    updateZoomLabel();
    if (textOverlayEl && !textOverlayEl.hidden) refreshTextOverlay(false);
  }

  // Draw the clone-source marker(s). The anchor crosshair (green, dashed)
  // shows where Alt+click placed the source. While a stroke is active, the
  // live source that actually feeds the stamp is drawn solid purple and
  // slides with the destination, with a faint guide line connecting the two
  // so the user can always see *which pixels* the cursor is sampling from.
  function paintCloneMarker(ctx, src, z, { color, dashed }) {
    const x = src.x * z;
    const y = src.y * z;
    ctx.save();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = color;
    ctx.setLineDash(dashed ? [4, 3] : []);
    ctx.beginPath();
    ctx.moveTo(x - 10, y); ctx.lineTo(x + 10, y);
    ctx.moveTo(x, y - 10); ctx.lineTo(x, y + 10);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function drawCloneSource(ctx, z) {
    const active = !!state.cloneSnapshot;
    // Anchor source (Alt-click position).
    paintCloneMarker(ctx, state.cloneSource, z, {
      color: '#10b981',
      dashed: !active,
    });
    // Live source that slides with the destination during a stroke.
    if (active && state.cloneCurrentSource) {
      const anchorX = state.cloneSource.x * z;
      const anchorY = state.cloneSource.y * z;
      const liveX = state.cloneCurrentSource.x * z;
      const liveY = state.cloneCurrentSource.y * z;
      ctx.save();
      ctx.strokeStyle = 'rgba(139,92,246,0.4)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(anchorX, anchorY);
      ctx.lineTo(liveX, liveY);
      ctx.stroke();
      ctx.restore();
      paintCloneMarker(ctx, state.cloneCurrentSource, z, {
        color: '#8b5cf6',
        dashed: false,
      });
    }
  }

  // Draw the selection overlay. A rectangular (marquee) selection gets the full
  // treatment: tint, marching ants, corner handles and a size badge. A *region*
  // selection (wand / lasso) is already painted pixel-accurately by its mask, so
  // it only gets a faint dashes-only bounding box for orientation — drawing the
  // rectangular tint/handles there made an irregular selection look like a
  // marquee rectangle and hid the actual shape underneath.
  function drawSelection(ctx, sel, z, { region = false } = {}) {
    const x = sel.x * z, y = sel.y * z, w = sel.w * z, h = sel.h * z;
    ctx.save();
    if (region) {
      // The region mask already paints the exact selected pixels. A rectangular
      // outline here is actively misleading (it reads as a marquee selection),
      // so a region selection draws no rectangle of any kind.
      ctx.restore();
      return;
    }
    // A translucent tint makes the selected area unmistakable on a busy photo —
    // a dashed outline alone disappears over textured pixels.
    ctx.fillStyle = 'rgba(16,185,129,0.16)';
    ctx.fillRect(x, y, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#000';
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x + 0.5, y + 0.5, w, h);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#10b981';
    ctx.lineDashOffset = 4;
    ctx.strokeRect(x + 0.5, y + 0.5, w, h);
    ctx.setLineDash([]);
    ctx.fillStyle = '#10b981';
    ctx.strokeStyle = '#04150f';
    for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
      ctx.fillRect(hx - 4, hy - 4, 8, 8);
      ctx.strokeRect(hx - 4, hy - 4, 8, 8);
    }
    if (w > 70 && h > 20) {
      const label = `${Math.round(sel.w)} × ${Math.round(sel.h)}`;
      ctx.font = '600 11px Inter, system-ui, sans-serif';
      const tagW = ctx.measureText(label).width + 12;
      ctx.fillStyle = 'rgba(4,21,15,0.85)';
      ctx.fillRect(x + 2, y + 2, tagW, 18);
      ctx.fillStyle = '#10b981';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, x + 8, y + 11);
    }
    ctx.restore();
  }

  function drawLassoPath(ctx, pts, z) {
    if (!pts || pts.length < 2) return;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x * z, pts[0].y * z);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x * z, pts[i].y * z);
    // Always close the path so the in-progress region reads as an area, not a
    // stray pencil line, and preview the same tint the finished region uses.
    ctx.closePath();
    ctx.fillStyle = 'rgba(16,185,129,0.28)';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#000';
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#10b981';
    ctx.lineDashOffset = 4;
    ctx.stroke();
    ctx.restore();
  }

  function drawCropOverlay(ctx, rect, z, cssW, cssH) {
    const x = rect.x * z, y = rect.y * z, w = rect.w * z, h = rect.h * z;
    ctx.save();
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(0, 0, cssW, y);
    ctx.fillRect(0, y + h, cssW, cssH - (y + h));
    ctx.fillRect(0, y, x, h);
    ctx.fillRect(x + w, y, cssW - (x + w), h);
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, w, h);
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 3; i++) {
      ctx.beginPath(); ctx.moveTo(x + (w * i / 3), y); ctx.lineTo(x + (w * i / 3), y + h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y + (h * i / 3)); ctx.lineTo(x + w, y + (h * i / 3)); ctx.stroke();
    }
    ctx.restore();
  }

  function drawSymmetryGuides(ctx, z, cssW, cssH) {
    ctx.save();
    ctx.strokeStyle = 'rgba(16,185,129,0.5)';
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1;
    if (state.symmetry === 'vertical' || state.symmetry === 'quad') {
      const mx = cssW / 2;
      ctx.beginPath(); ctx.moveTo(mx, 0); ctx.lineTo(mx, cssH); ctx.stroke();
    }
    if (state.symmetry === 'horizontal' || state.symmetry === 'quad') {
      const my = cssH / 2;
      ctx.beginPath(); ctx.moveTo(0, my); ctx.lineTo(cssW, my); ctx.stroke();
    }
    ctx.restore();
  }

  function updateZoomLabel() {
    const el = document.getElementById('zoomlabel');
    if (el && editor) el.textContent = Math.round(editor.zoom * 100) + '%';
  }

  // ---- Brush helpers ----
  function targetCtx() {
    if (!editor) return null;
    if (state.maskMode) return editor.maskCanvas.getContext('2d');
    const layer = editor.active;
    return layer && !layer.locked ? layer.ctx : null;
  }

  function brushColor() {
    return state.maskMode ? '#ffffff' : state.fg;
  }

  function hexToRgbArray(hex) {
    const v = hex.replace('#', '');
    const n = v.length === 3 ? v.split('').map(c => c + c).join('') : v;
    const num = parseInt(n, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function strokeSegment(from, to, extraAlpha = 1) {
    const layer = editor && editor.active;
    if (!state.maskMode && layer && state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => strokeSegmentRaw(from, to, extraAlpha));
      return;
    }
    strokeSegmentRaw(from, to, extraAlpha);
  }

  function strokeSegmentRaw(from, to, extraAlpha = 1) {
    const ctx = targetCtx();
    if (!ctx) return;
    const clipped = clipToSelection(ctx);
    const size = state.size;
    const alpha = Math.min(1, state.opacity * extraAlpha);
    const composite = state.maskMode ? 'source-over'
      : (state.tool === 'eraser' ? 'destination-out' : 'source-over');

    const paintAt = (fx, fy, tx, ty) => {
      ctx.save();
      ctx.globalCompositeOperation = composite;
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = brushColor();
      ctx.fillStyle = brushColor();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = size;

      if (state.hardness >= 0.99) {
        ctx.beginPath();
        ctx.moveTo(fx, fy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
      } else {
        const steps = Math.max(1, Math.ceil(Math.hypot(tx - fx, ty - fy) / Math.max(1, size * 0.25)));
        for (let i = 0; i <= steps; i++) {
          const t = i / steps;
          const px = fx + (tx - fx) * t;
          const py = fy + (ty - fy) * t;
          const r = size / 2;
          const grad = ctx.createRadialGradient(px, py, r * state.hardness, px, py, r);
          if (state.maskMode) {
            grad.addColorStop(0, `rgba(255,255,255,${alpha})`);
            grad.addColorStop(1, 'rgba(255,255,255,0)');
          } else if (state.tool === 'eraser') {
            grad.addColorStop(0, `rgba(0,0,0,${alpha})`);
            grad.addColorStop(1, 'rgba(0,0,0,0)');
          } else {
            const c = hexToRgbArray(state.fg);
            grad.addColorStop(0, `rgba(${c[0]},${c[1]},${c[2]},${alpha})`);
            grad.addColorStop(1, `rgba(${c[0]},${c[1]},${c[2]},0)`);
          }
          ctx.beginPath();
          ctx.fillStyle = grad;
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    };

    paintAt(from.x, from.y, to.x, to.y);

    // Symmetry mirrors.
    const W = editor.width, H = editor.height;
    if (state.symmetry === 'vertical' || state.symmetry === 'quad') {
      paintAt(W - from.x, from.y, W - to.x, to.y);
    }
    if (state.symmetry === 'horizontal' || state.symmetry === 'quad') {
      paintAt(from.x, H - from.y, to.x, H - to.y);
    }
    if (state.symmetry === 'quad') {
      paintAt(W - from.x, H - from.y, W - to.x, H - to.y);
    }

    if (clipped) ctx.restore();
    const layer = editor.active;
    if (!state.maskMode && layer) layer.invalidate();
  }

  // ---- Selection plumbing ----------------------------------------------------
  // A selection is a bbox in image pixels plus an optional region mask (wand /
  // lasso). Every destructive tool honours it, so making a selection actually
  // *does* something: brush, eraser, shapes, gradient, fill, blur, smudge,
  // clone and text are all clipped to the selected rectangle.
  function selectionBounds() {
    if (!editor) return null;
    const sel = state.selection;
    if (!sel || sel.w < 1 || sel.h < 1) return null;
    if (sel.x <= 0 && sel.y <= 0 && sel.w >= editor.width && sel.h >= editor.height) return null;
    return {
      x0: Math.max(0, Math.floor(sel.x)),
      y0: Math.max(0, Math.floor(sel.y)),
      x1: Math.min(editor.width - 1, Math.ceil(sel.x + sel.w) - 1),
      y1: Math.min(editor.height - 1, Math.ceil(sel.y + sel.h) - 1),
    };
  }

  // Run `painter()` bounded by the active selection. Rectangular selections are
  // clipped cheaply with a canvas path; pixel-region selections (wand / lasso)
  // are enforced exactly by re-compositing the touched bbox through the region
  // mask, so a stroke can never spill outside the irregular shape the user sees.
  function withRegionMask(layer, painter) {
    const bounds = selectionBounds();
    const region = state.wandRegion;
    if (!layer || !region || !region.canvas || !bounds) return painter();
    const w = bounds.x1 - bounds.x0 + 1;
    const h = bounds.y1 - bounds.y0 + 1;
    const before = window.makeCanvas(w, h);
    before.getContext('2d').drawImage(layer.canvas, bounds.x0, bounds.y0, w, h, 0, 0, w, h);
    const result = painter();
    const after = window.makeCanvas(w, h);
    after.getContext('2d').drawImage(layer.canvas, bounds.x0, bounds.y0, w, h, 0, 0, w, h);
    const actx = after.getContext('2d');
    actx.globalCompositeOperation = 'destination-in';
    actx.drawImage(region.canvas, bounds.x0, bounds.y0, w, h, 0, 0, w, h);
    const ctx = layer.ctx;
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(bounds.x0, bounds.y0, w, h);
    ctx.drawImage(before, bounds.x0, bounds.y0);
    ctx.drawImage(after, bounds.x0, bounds.y0);
    ctx.restore();
    layer.invalidate();
    return result;
  }

  // Install the active selection as a clip on `ctx`. Returns true when a clip
  // was pushed and the caller therefore owes a ctx.restore().
  function clipToSelection(ctx) {
    const bounds = selectionBounds();
    if (!bounds) return false;
    ctx.save();
    ctx.beginPath();
    ctx.rect(bounds.x0, bounds.y0, bounds.x1 - bounds.x0 + 1, bounds.y1 - bounds.y0 + 1);
    ctx.clip();
    return true;
  }

  // Region-aware clipboard: only the actually-selected pixels are copied, with
  // their original position remembered so Paste drops them back in place.
  function copySelectionContent() {
    const layer = editor && editor.active;
    if (!layer) return false;
    const bounds = selectionBounds();
    if (!bounds) {
      editor.clipboard = layer.snapshot();
      editor.clipboardOrigin = { x: 0, y: 0 };
      announce('Copied the whole layer');
      return true;
    }
    const w = bounds.x1 - bounds.x0 + 1;
    const h = bounds.y1 - bounds.y0 + 1;
    const out = window.makeCanvas(w, h);
    const octx = out.getContext('2d');
    octx.drawImage(layer.canvas, bounds.x0, bounds.y0, w, h, 0, 0, w, h);
    if (state.wandRegion && state.wandRegion.canvas) {
      octx.globalCompositeOperation = 'destination-in';
      octx.drawImage(state.wandRegion.canvas, bounds.x0, bounds.y0, w, h, 0, 0, w, h);
    }
    editor.clipboard = out;
    editor.clipboardOrigin = { x: bounds.x0, y: bounds.y0 };
    announce('Copied selection');
    return true;
  }

  // Erase the selected pixels. A rectangular selection clears its rect; a
  // region selection (wand / lasso) is erased *through its mask* with
  // `destination-out`, so only the irregular shape the user sees is removed —
  // never the surrounding bbox corners.
  function eraseSelectionContent() {
    const layer = editor && editor.active;
    if (!layer || layer.locked) return false;
    const bounds = selectionBounds();
    if (!bounds) return false;
    const region = state.wandRegion;
    if (region && region.canvas) {
      const ctx = layer.ctx;
      ctx.save();
      ctx.globalCompositeOperation = 'destination-out';
      ctx.drawImage(region.canvas, 0, 0);
      ctx.restore();
    } else {
      layer.ctx.clearRect(bounds.x0, bounds.y0, bounds.x1 - bounds.x0 + 1, bounds.y1 - bounds.y0 + 1);
    }
    layer.invalidate();
    return true;
  }

  function cutSelectionContent() {
    if (!copySelectionContent()) return false;
    if (!eraseSelectionContent()) return false;
    editor.commit('Cut');
    draw();
    return true;
  }

  function pasteClipboardContent() {
    if (!editor || !editor.clipboard) return false;
    const layer = editor.active || editor.addLayer({ name: 'Pasted' });
    const at = editor.clipboardOrigin || { x: 0, y: 0 };
    layer.ctx.drawImage(editor.clipboard, at.x, at.y);
    layer.invalidate();
    editor.commit('Paste');
    draw();
    return true;
  }

  function selectAll() {
    if (!editor) return;
    state.wandRegion = null;
    state.lassoPoints = null;
    state.selection = { x: 0, y: 0, w: editor.width, h: editor.height };
    editor.setSelection(state.selection);
    announceSelection(state.selection);
    draw();
  }

  function clearSelectionState() {
    const had = !!(state.selection || state.wandRegion || state.lassoPoints);
    state.selection = null;
    state.wandRegion = null;
    state.lassoPoints = null;
    state.cropRect = null;
    if (editor) editor.clearSelection();
    if (had) announce('Selection cleared');
    draw();
  }

  function announce(text) {
    const pill = document.getElementById('statusPill');
    if (pill) pill.textContent = text;
    try { window.EditorAI?.toast?.(text, 'success', 2400); } catch {}
  }

  function announceSelection(sel) {
    if (!sel) { announce('Selection cleared'); return; }
    announce(`Selection ${Math.round(sel.w)} × ${Math.round(sel.h)} — edits stay inside it (Esc to clear)`);
  }

  // Bounded, fast flood scan shared by the fill bucket and the magic wand.
  // `match(pixelIndex)` and `paint(pixelIndex)` work on flat pixel indices.
  // A typed-array stack marked on push caps the stack at w*h entries, so a
  // large smooth region can never stall the UI or throw.
  function floodSelect({ w, h, seedX, seedY, match, paint, contiguous = true, bounds = null }) {
    if (contiguous) {
      const seen = new Uint8Array(w * h);
      const stack = new Int32Array(w * h);
      const inside = bounds
        ? (x, y) => x >= bounds.x0 && x <= bounds.x1 && y >= bounds.y0 && y <= bounds.y1
        : () => true;
      let sp = 0;
      const seed = seedY * w + seedX;
      seen[seed] = 1;
      stack[sp++] = seed;
      while (sp > 0) {
        const p = stack[--sp];
        if (!match(p)) continue;
        paint(p);
        const x = p % w;
        const y = (p - x) / w;
        if (x > 0 && !seen[p - 1] && inside(x - 1, y)) { seen[p - 1] = 1; stack[sp++] = p - 1; }
        if (x < w - 1 && !seen[p + 1] && inside(x + 1, y)) { seen[p + 1] = 1; stack[sp++] = p + 1; }
        if (y > 0 && !seen[p - w] && inside(x, y - 1)) { seen[p - w] = 1; stack[sp++] = p - w; }
        if (y < h - 1 && !seen[p + w] && inside(x, y + 1)) { seen[p + w] = 1; stack[sp++] = p + w; }
      }
      return;
    }
    const x0 = bounds ? Math.max(0, bounds.x0) : 0;
    const x1 = bounds ? Math.min(w - 1, bounds.x1) : w - 1;
    const y0 = bounds ? Math.max(0, bounds.y0) : 0;
    const y1 = bounds ? Math.min(h - 1, bounds.y1) : h - 1;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = y * w + x;
        if (match(p)) paint(p);
      }
    }
  }

  // ---- Flood fill ----
  function floodFill(x, y, hex) {
    const layer = editor.active;
    if (!layer || state.maskMode || layer.locked) return;
    if (state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => floodFillRaw(x, y, hex));
      return;
    }
    floodFillRaw(x, y, hex);
  }

  function floodFillRaw(x, y, hex) {
    const layer = editor.active;
    if (!layer) return;
    const w = layer.width, h = layer.height;
    x = Math.floor(x); y = Math.floor(y);
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    const ctx = layer.ctx;
    const img = ctx.getImageData(0, 0, w, h);
    const data = img.data;
    const idx = (y * w + x) * 4;
    const sr = data[idx], sg = data[idx + 1], sb = data[idx + 2], sa = data[idx + 3];
    const rgb = hexToRgbArray(hex);
    const tol = state.fillTol;
    if (Math.abs(sr - rgb[0]) < 2 && Math.abs(sg - rgb[1]) < 2 && Math.abs(sb - rgb[2]) < 2 && sa === 255) return;
    const match = (p) => {
      const i = p * 4;
      return Math.abs(data[i] - sr) <= tol && Math.abs(data[i + 1] - sg) <= tol &&
        Math.abs(data[i + 2] - sb) <= tol && Math.abs(data[i + 3] - sa) <= tol;
    };
    floodSelect({
      w, h, seedX: x, seedY: y, match, contiguous: true, bounds: selectionBounds(),
      paint: (p) => {
        const i = p * 4;
        data[i] = rgb[0]; data[i + 1] = rgb[1]; data[i + 2] = rgb[2]; data[i + 3] = 255;
      },
    });
    ctx.putImageData(img, 0, 0);
    layer.invalidate();
  }

  // ---- Blur / smudge ----
  function blurAt(pt, radius) {
    const layer = editor.active;
    if (!layer || layer.locked || state.maskMode) return;
    if (state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => blurAtRaw(pt, radius));
      return;
    }
    blurAtRaw(pt, radius);
  }

  function blurAtRaw(pt, radius) {
    const layer = editor.active;
    if (!layer) return;
    const ctx = layer.ctx;
    const r = Math.max(1, Math.round(radius));
    const size = r * 2;
    const sx = Math.max(0, Math.round(pt.x) - r);
    const sy = Math.max(0, Math.round(pt.y) - r);
    const sw = Math.min(size, layer.width - sx);
    const sh = Math.min(size, layer.height - sy);
    if (sw <= 0 || sh <= 0) return;
    const clipped = clipToSelection(ctx);
    try {
      const snap = ctx.getImageData(sx, sy, sw, sh);
      const tmp = window.makeCanvas(sw, sh);
      tmp.getContext('2d').putImageData(snap, 0, 0);
      ctx.save();
      ctx.filter = `blur(${Math.max(1, r / 3)}px)`;
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = state.opacity;
      ctx.drawImage(tmp, sx, sy);
      ctx.restore();
    } catch {}
    if (clipped) ctx.restore();
    layer.invalidate();
  }

  function smudgeAt(from, to, strength) {
    const layer = editor.active;
    if (!layer || layer.locked || state.maskMode) return;
    if (state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => smudgeAtRaw(from, to, strength));
      return;
    }
    smudgeAtRaw(from, to, strength);
  }

  function smudgeAtRaw(from, to, strength) {
    const layer = editor.active;
    if (!layer) return;
    const ctx = layer.ctx;
    const r = Math.max(1, Math.round(state.size / 2));
    const sx = Math.max(0, Math.round(from.x) - r);
    const sy = Math.max(0, Math.round(from.y) - r);
    const sw = Math.min(r * 2, layer.width - sx);
    const sh = Math.min(r * 2, layer.height - sy);
    if (sw <= 0 || sh <= 0) return;
    const clipped = clipToSelection(ctx);
    try {
      const snap = ctx.getImageData(sx, sy, sw, sh);
      const tmp = window.makeCanvas(sw, sh);
      tmp.getContext('2d').putImageData(snap, 0, 0);
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      ctx.save();
      ctx.globalAlpha = Math.min(1, strength * state.opacity * 1.4);
      ctx.drawImage(tmp, sx + dx, sy + dy);
      ctx.restore();
    } catch {}
    if (clipped) ctx.restore();
    layer.invalidate();
  }

  // ---- Clone stamp ----
  // Reads from a stroke-start snapshot so a sliding source region never reads
  // pixels that the clone stroke itself just painted.
  function cloneAt(pt, source, snapshot) {
    const layer = editor.active;
    if (!layer || layer.locked || state.maskMode || !source || !snapshot) return false;
    if (state.wandRegion && state.wandRegion.canvas) {
      return withRegionMask(layer, () => cloneAtRaw(pt, source, snapshot));
    }
    return cloneAtRaw(pt, source, snapshot);
  }

  function cloneAtRaw(pt, source, snapshot) {
    const layer = editor.active;
    if (!layer) return false;
    const r = Math.max(1, Math.round(state.size / 2));
    const sx = Math.round(source.x) - r;
    const sy = Math.round(source.y) - r;
    if (sx < 0 || sy < 0 || sx + r * 2 > snapshot.width || sy + r * 2 > snapshot.height) {
      return false;
    }
    const ctx = layer.ctx;
    const clipped = clipToSelection(ctx);
    try {
      const snap = snapshot.getContext('2d').getImageData(sx, sy, r * 2, r * 2);
      const tmp = window.makeCanvas(r * 2, r * 2);
      tmp.getContext('2d').putImageData(snap, 0, 0);
      ctx.save();
      ctx.globalAlpha = state.opacity;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(tmp, Math.round(pt.x) - r, Math.round(pt.y) - r);
      ctx.restore();
    } catch (err) {
      if (clipped) ctx.restore();
      console.warn('Clone stamp failed:', err);
      return false;
    }
    if (clipped) ctx.restore();
    layer.invalidate();
    return true;
  }

  // ---- Shapes ----
  function drawShapePreview(a, b) {
    draw();
    viewCtx.save();
    viewCtx.strokeStyle = state.fg;
    viewCtx.fillStyle = state.fg;
    viewCtx.globalAlpha = state.opacity;
    viewCtx.lineWidth = state.size;
    const z = editor.zoom;
    const x = Math.min(a.x, b.x) * z, y = Math.min(a.y, b.y) * z;
    const w = Math.abs(b.x - a.x) * z, h = Math.abs(b.y - a.y) * z;
    if (state.tool === 'rect') {
      if (state.shapeFill) viewCtx.fillRect(x, y, w, h);
      else viewCtx.strokeRect(x, y, w, h);
    } else if (state.tool === 'ellipse') {
      viewCtx.beginPath();
      viewCtx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
      if (state.shapeFill) viewCtx.fill();
      else viewCtx.stroke();
    } else if (state.tool === 'line') {
      viewCtx.beginPath();
      viewCtx.moveTo(a.x * z, a.y * z);
      viewCtx.lineTo(b.x * z, b.y * z);
      viewCtx.stroke();
    }
    viewCtx.restore();
  }

  function constrainedPoint(a, b, shift) {
    if (!shift) return b;
    const dx = b.x - a.x, dy = b.y - a.y;
    if (['rect', 'ellipse'].includes(state.tool)) {
      const m = Math.max(Math.abs(dx), Math.abs(dy));
      return { x: a.x + Math.sign(dx || 1) * m, y: a.y + Math.sign(dy || 1) * m };
    }
    if (state.tool === 'line') {
      const ang = Math.atan2(dy, dx);
      const snap = Math.round(ang / (Math.PI / 4)) * (Math.PI / 4);
      const len = Math.hypot(dx, dy);
      return { x: a.x + Math.cos(snap) * len, y: a.y + Math.sin(snap) * len };
    }
    return b;
  }

  function commitShape(a, b) {
    const layer = editor && editor.active;
    if (!state.maskMode && layer && state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => commitShapeRaw(a, b));
      return;
    }
    commitShapeRaw(a, b);
  }

  function commitShapeRaw(a, b) {
    const ctx = targetCtx();
    if (!ctx) return;
    const clipped = clipToSelection(ctx);
    ctx.save();
    ctx.globalAlpha = state.opacity;
    ctx.strokeStyle = brushColor();
    ctx.fillStyle = brushColor();
    ctx.lineWidth = state.size;
    const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
    const w = Math.abs(b.x - a.x), h = Math.abs(b.y - a.y);
    ctx.beginPath();
    if (state.tool === 'rect') ctx.rect(x, y, w, h);
    else if (state.tool === 'ellipse') ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
    else if (state.tool === 'line') { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
    if (state.shapeFill && state.tool !== 'line') ctx.fill();
    else ctx.stroke();
    ctx.restore();
    if (clipped) ctx.restore();
    if (!state.maskMode && editor.active) editor.active.invalidate();
  }

  // ---- Gradient ----
  function commitGradient(a, b) {
    const layer = editor && editor.active;
    if (!state.maskMode && layer && state.wandRegion && state.wandRegion.canvas) {
      withRegionMask(layer, () => commitGradientRaw(a, b));
      return;
    }
    commitGradientRaw(a, b);
  }

  function commitGradientRaw(a, b) {
    const ctx = targetCtx();
    if (!ctx) return;
    const clipped = clipToSelection(ctx);
    ctx.save();
    ctx.globalAlpha = state.opacity;
    let grad;
    if (state.gradType === 'radial') {
      const r = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y));
      grad = ctx.createRadialGradient(a.x, a.y, 0, a.x, a.y, r);
    } else {
      grad = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
    }
    grad.addColorStop(0, state.fg);
    grad.addColorStop(1, state.bg);
    ctx.fillStyle = grad;
    if (editor.selection) {
      ctx.fillRect(editor.selection.x, editor.selection.y, editor.selection.w, editor.selection.h);
    } else {
      ctx.fillRect(0, 0, editor.width, editor.height);
    }
    ctx.restore();
    if (clipped) ctx.restore();
    if (!state.maskMode && editor.active) editor.active.invalidate();
  }

  // ---- Picker ----
  function pickColor(pt) {
    const comp = editor.compositeFull();
    const x = Math.max(0, Math.min(comp.width - 1, Math.floor(pt.x)));
    const y = Math.max(0, Math.min(comp.height - 1, Math.floor(pt.y)));
    const d = comp.getContext('2d').getImageData(x, y, 1, 1).data;
    const hex = '#' + [d[0], d[1], d[2]].map(v => v.toString(16).padStart(2, '0')).join('');
    state.fg = hex;
    document.dispatchEvent(new CustomEvent('oig:color', { detail: { fg: hex } }));
  }

  // ---- Text (interactive overlay editor) ------------------------------------
  // Placing text opens a floatable, resizable overlay box in screen space whose
  // geometry is tracked back to image coordinates. The user can pick family,
  // size, weight, style, alignment and color, drag the box to move, resize via
  // the corner handle (which scales the font size), then Apply to rasterize into
  // the active layer as a single history step.
  let textOverlayEl = null;
  let textAreaEl = null;
  let textBoxEl = null;
  let textDragState = null;

  const FONT_STACKS = {
    'Inter': 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif',
    'Arial': 'Arial, Helvetica, sans-serif',
    'Helvetica': 'Helvetica, Arial, sans-serif',
    'Georgia': 'Georgia, "Times New Roman", serif',
    'Times New Roman': '"Times New Roman", Times, serif',
    'Courier New': '"Courier New", Courier, monospace',
    'Verdana': 'Verdana, Geneva, sans-serif',
    'Trebuchet MS': '"Trebuchet MS", "Lucida Sans", sans-serif',
    'Impact': 'Impact, Charcoal, sans-serif',
    'Comic Sans MS': '"Comic Sans MS", "Comic Sans", cursive',
  };

  function ensureTextState() {
    if (!state.textEditing) {
      state.textEditing = {
        active: false, x: 0, y: 0, w: 320, h: 80,
        fontSize: 40, fontFamily: 'Inter', bold: false, italic: false,
        align: 'left', color: '#ffffff', value: '',
      };
    }
    return state.textEditing;
  }

  function cssFont(ts) {
    const stack = FONT_STACKS[ts.fontFamily] || FONT_STACKS.Inter;
    return `${ts.italic ? 'italic ' : ''}${ts.bold ? '700 ' : '400 '}${ts.fontSize}px ${stack}`;
  }

  function buildTextOverlay() {
    if (textOverlayEl) return;
    const overlay = document.createElement('div');
    overlay.className = 'text-editor';
    overlay.hidden = true;
    overlay.innerHTML = `
      <div class="te-box" data-te-box>
        <div class="te-grip" data-te-grip title="Drag to move">⠿⠿ text</div>
        <textarea class="te-input" data-te-input spellcheck="false" placeholder="Type here…"></textarea>
        <span class="te-handle" data-te-handle title="Drag to resize"></span>
      </div>
      <div class="te-toolbar">
        <select data-te="family" class="te-family" title="Font"></select>
        <input type="number" data-te="size" class="te-size" min="4" max="400" value="40" title="Font size">
        <button type="button" data-te="bold" class="te-btn" title="Bold"><b>B</b></button>
        <button type="button" data-te="italic" class="te-btn" title="Italic"><i>I</i></button>
        <select data-te="align" class="te-align" title="Alignment">
          <option value="left">⯇ Left</option>
          <option value="center">≡ Center</option>
          <option value="right">⯈ Right</option>
        </select>
        <input type="color" data-te="color" class="te-color" value="#ffffff" title="Text color">
        <button type="button" data-te="apply" class="te-btn te-apply" title="Apply text (Enter)">✓ Apply</button>
        <button type="button" data-te="cancel" class="te-btn te-cancel" title="Cancel (Esc)">✕</button>
      </div>`;
    document.body.appendChild(overlay);

    textOverlayEl = overlay;
    textBoxEl = overlay.querySelector('[data-te-box]');
    textAreaEl = overlay.querySelector('[data-te-input]');

    // Populate font family options.
    const family = overlay.querySelector('[data-te="family"]');
    Object.keys(FONT_STACKS).forEach(name => {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = name;
      family.appendChild(opt);
    });

    bindTextOverlayControls();
  }

  function bindTextOverlayControls() {
    const overlay = textOverlayEl;
    const ts = ensureTextState();

    overlay.querySelector('[data-te="family"]').addEventListener('change', (e) => {
      ts.fontFamily = e.target.value; refreshTextOverlay();
    });
    overlay.querySelector('[data-te="size"]').addEventListener('input', (e) => {
      ts.fontSize = Math.max(4, Math.min(400, +e.target.value || 40));
      // Keep box tall enough for the new font.
      ts.h = Math.max(ts.h, ts.fontSize * 1.35);
      refreshTextOverlay();
    });
    overlay.querySelector('[data-te="bold"]').addEventListener('click', () => {
      ts.bold = !ts.bold; refreshTextOverlay();
    });
    overlay.querySelector('[data-te="italic"]').addEventListener('click', () => {
      ts.italic = !ts.italic; refreshTextOverlay();
    });
    overlay.querySelector('[data-te="align"]').addEventListener('change', (e) => {
      ts.align = e.target.value; refreshTextOverlay();
    });
    overlay.querySelector('[data-te="color"]').addEventListener('input', (e) => {
      ts.color = e.target.value; refreshTextOverlay();
    });
    overlay.querySelector('[data-te="apply"]').addEventListener('click', (e) => {
      e.stopPropagation(); commitText();
    });
    overlay.querySelector('[data-te="cancel"]').addEventListener('click', (e) => {
      e.stopPropagation(); cancelText();
    });
    textAreaEl.addEventListener('input', () => {
      ts.value = textAreaEl.value;
      const lines = ts.value.split('\n').length;
      ts.h = Math.max(ts.fontSize * 1.35, lines * ts.fontSize * 1.25 + ts.fontSize * 0.4);
      refreshTextOverlay(false);
    });
    textAreaEl.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); commitText(); }
      if (e.key === 'Escape') { e.preventDefault(); cancelText(); }
    });
    // Prevent the text tool from being triggered by clicks within the overlay.
    overlay.addEventListener('pointerdown', (e) => e.stopPropagation());

    // Drag the grip strip to move the text box.
    const gripEl = overlay.querySelector('[data-te-grip]');
    gripEl.addEventListener('pointerdown', (e) => {
      e.preventDefault(); e.stopPropagation();
      textDragState = { mode: 'move', startX: e.clientX, startY: e.clientY, ox: ts.x, oy: ts.y };
      gripEl.setPointerCapture(e.pointerId);
    });
    overlay.querySelector('[data-te-handle]').addEventListener('pointerdown', (e) => {
      e.preventDefault(); e.stopPropagation();
      textDragState = { mode: 'resize', startX: e.clientX, startY: e.clientY, ow: ts.w, oh: ts.h, ofs: ts.fontSize };
      e.target.setPointerCapture(e.pointerId);
    });
    window.addEventListener('pointermove', (e) => {
      if (!textDragState) return;
      const zoom = editor ? editor.zoom : 1;
      if (textDragState.mode === 'move') {
        // Allow free movement (including slightly off-canvas) so text can be
        // placed anywhere; clamp only to a generous margin around the document.
        ts.x = Math.round(textDragState.ox + (e.clientX - textDragState.startX) / zoom);
        ts.y = Math.round(textDragState.oy + (e.clientY - textDragState.startY) / zoom);
      } else {
        const dw = (e.clientX - textDragState.startX) / zoom;
        const dh = (e.clientY - textDragState.startY) / zoom;
        ts.w = Math.max(16, textDragState.ow + dw);
        ts.h = Math.max(16, textDragState.oh + dh);
        // Scale font with the smaller of the two resize ratios so the type keeps
        // fitting as the box shrinks or grows.
        const ratio = Math.max(0.1, Math.min(ts.w / Math.max(1, textDragState.ow), ts.h / Math.max(1, textDragState.oh)));
        ts.fontSize = Math.max(4, Math.min(400, Math.round(textDragState.ofs * ratio)));
        const sizeInput = overlay.querySelector('[data-te="size"]');
        if (sizeInput) sizeInput.value = ts.fontSize;
      }
      refreshTextOverlay(false);
    });
    window.addEventListener('pointerup', () => { textDragState = null; });
  }

  function refreshTextOverlay(syncInputs = true) {
    if (!textOverlayEl || !editor) return;
    const ts = ensureTextState();
    const zoom = editor.zoom;
    // #stage is already positioned at (editor.panX, editor.panY) via
    // applyStageLayout(), so its bounding rect already includes the pan. Adding
    // panX/panY again would double-count it and drift the overlay away from the
    // image (which is why dragging left "stuck" and the box never matched).
    const rect = stage.getBoundingClientRect();
    const left = rect.left + ts.x * zoom;
    const top = rect.top + ts.y * zoom;
    textOverlayEl.style.left = `${left}px`;
    textOverlayEl.style.top = `${top}px`;
    textBoxEl.style.width = `${Math.max(20, ts.w * zoom)}px`;
    textBoxEl.style.height = `${Math.max(20, ts.h * zoom)}px`;
    textAreaEl.style.font = cssFont({ ...ts, fontSize: ts.fontSize * zoom });
    textAreaEl.style.textAlign = ts.align;
    textAreaEl.style.color = ts.color;
    if (syncInputs) {
      const overlay = textOverlayEl;
      overlay.querySelector('[data-te="family"]').value = ts.fontFamily;
      overlay.querySelector('[data-te="size"]').value = ts.fontSize;
      overlay.querySelector('[data-te="align"]').value = ts.align;
      overlay.querySelector('[data-te="color"]').value = ts.color;
      overlay.querySelector('[data-te="bold"]').classList.toggle('active', ts.bold);
      overlay.querySelector('[data-te="italic"]').classList.toggle('active', ts.italic);
      if (textAreaEl.value !== ts.value) textAreaEl.value = ts.value;
    }
  }

  function openTextEditor(pt) {
    if (!editor) return;
    buildTextOverlay();
    const ts = ensureTextState();
    ts.active = true;
    ts.x = Math.round(pt.x);
    ts.y = Math.round(pt.y);
    ts.w = Math.max(120, Math.min(editor.width - ts.x, 360));
    ts.h = Math.max(ts.fontSize * 1.35, 64);
    ts.color = state.fg || '#ffffff';
    ts.value = '';
    textOverlayEl.hidden = false;
    refreshTextOverlay();
    requestAnimationFrame(() => textAreaEl.focus());
  }

  function commitText() {
    const ts = ensureTextState();
    if (!ts.value.trim()) { cancelText(); return; }
    const ctx = targetCtx();
    if (ctx) {
      const paint = () => {
      const clipped = clipToSelection(ctx);
      ctx.save();
      ctx.globalAlpha = state.opacity;
      ctx.fillStyle = ts.color;
      ctx.font = cssFont(ts);
      // Match the on-screen textarea: text starts at the box's top-left with a
      // top alignment and lines spaced by lineHeight. Using the box edges
      // consistently for left/center/right keeps the rasterized result aligned
      // exactly where the live preview showed it (no post-apply left jump).
      ctx.textBaseline = 'top';
      ctx.textAlign = ts.align;
      const lineHeight = ts.fontSize * 1.25;
      const lines = ts.value.split('\n');
      let anchorX = ts.x;
      if (ts.align === 'center') anchorX = ts.x + ts.w / 2;
      else if (ts.align === 'right') anchorX = ts.x + ts.w;
      lines.forEach((line, i) => {
        ctx.fillText(line, anchorX, ts.y + i * lineHeight);
      });
      ctx.restore();
      if (clipped) ctx.restore();
      };
      const layer = editor.active;
      if (state.wandRegion && state.wandRegion.canvas && layer && !state.maskMode) {
        withRegionMask(layer, paint);
      } else {
        paint();
      }
      if (!state.maskMode && editor.active) editor.active.invalidate();
      editor.commit('Text');
    }
    closeTextEditor();
  }

  function cancelText() {
    closeTextEditor();
  }

  function closeTextEditor() {
    if (textOverlayEl) textOverlayEl.hidden = true;
    const ts = ensureTextState();
    ts.active = false;
    state.textValue = '';
    if (editor) draw();
  }

  // ---- Pointer events ----
  function pointerDown(e) {
    if (!editor) return;
    view.setPointerCapture(e.pointerId);
    const pt = toImage(e.clientX, e.clientY);
    if (state.tool === 'hand' || state.spaceDown) {
      state.panning = true;
      state.last = { clientX: e.clientX, clientY: e.clientY, panX: editor.panX, panY: editor.panY };
      updateCursor();
      return;
    }
    if (state.tool === 'picker') { pickColor(pt); return; }
    if (state.tool === 'move') {
      const layer = editor.active;
      if (layer && !layer.locked) {
        state.moving = { layerId: layer.id, base: layer.snapshot(), last: pt };
        state.drawing = true;
      }
      return;
    }
    if (state.tool === 'fill') {
      floodFill(pt.x, pt.y, state.fg);
      editor.commit('Fill');
      draw();
      return;
    }
    if (state.tool === 'clone') {
      if (e.altKey) {
        e.preventDefault();
        const r = Math.max(1, Math.round(state.size / 2));
        state.cloneSource = {
          x: Math.max(r, Math.min(editor.width - r, pt.x)),
          y: Math.max(r, Math.min(editor.height - r, pt.y)),
        };
        state.cloneAnchor = null;
        state.cloneSnapshot = null;
        draw();
        return;
      }
      if (!state.cloneSource) {
        // Clone needs an Alt+click source first. Highlight the hint so the
        // user gets immediate feedback instead of a silent no-op.
        const hint = document.getElementById('cloneOpts');
        if (hint) {
          hint.style.outline = '1px solid #f59e0b';
          setTimeout(() => { hint.style.outline = ''; }, 1400);
        }
        return;
      }
      const layer = editor.active;
      if (!layer || layer.locked) return;
      if (!state.cloneSnapshot) {
        state.cloneSnapshot = layer.snapshot();
        state.cloneAnchor = pt;
        // At the very first dab the offset is zero, so the live source
        // coincides with the anchor source.
        state.cloneCurrentSource = { x: state.cloneSource.x, y: state.cloneSource.y };
      }
      state.drawing = true;
      state.last = pt;
      cloneAt(pt, state.cloneSource, state.cloneSnapshot);
      draw();
      return;
    }
    if (state.tool === 'text') {
      if (textOverlayEl && !textOverlayEl.hidden) {
        // Clicking the canvas while editing commits the current text first.
        commitText();
      }
      openTextEditor(pt);
      return;
    }
    if (state.tool === 'wand') {
      applyMagicWand(pt, {
        contiguous: !e.shiftKey,
        tolerance: state.wandTol ?? state.fillTol,
        // A fresh click must NOT be constrained by the previous wand result,
        // otherwise every click after the first stays trapped inside that
        // bbox and tolerance changes appear to do nothing. Alt+click opts in.
        restrictToSelection: e.altKey,
      });
      return;
    }
    if (state.tool === 'lasso') {
      state.drawing = true;
      state.wandRegion = null;
      state.lassoPoints = [{ x: pt.x, y: pt.y }];
      state.start = { x: pt.x, y: pt.y };
      state.last = pt;
      draw();
      return;
    }
    if (state.tool === 'select' || state.tool === 'crop') {
      if (state.tool === 'select') state.wandRegion = null;
      state.drawing = true;
      state.start = { x: Math.round(pt.x), y: Math.round(pt.y) };
      state.last = pt;
      return;
    }
    if (state.tool === 'gradient') {
      state.drawing = true;
      state.start = pt;
      state.last = pt;
      return;
    }
    state.drawing = true;
    state.last = pt;
    state.start = pt;
    if (['brush', 'eraser', 'airbrush', 'blur', 'smudge'].includes(state.tool)) {
      if (state.tool === 'brush' || state.tool === 'eraser') strokeSegment(pt, { x: pt.x + 0.01, y: pt.y });
      else if (state.tool === 'airbrush') strokeSegment(pt, { x: pt.x + 0.01, y: pt.y }, state.flow);
      else if (state.tool === 'blur') blurAt(pt, state.size);
      draw();
    }
  }

  function pointerMove(e) {
    if (!editor) return;
    if (state.panning) {
      editor.panX = state.last.panX + (e.clientX - state.last.clientX);
      editor.panY = state.last.panY + (e.clientY - state.last.clientY);
      applyStageLayout();
      return;
    }
    if (!state.drawing) return;
    const pt = toImage(e.clientX, e.clientY);
    if (state.tool === 'move' && state.moving) {
      const layer = editor.layers.find(l => l.id === state.moving.layerId);
      if (layer) {
        const dx = pt.x - state.moving.last.x;
        const dy = pt.y - state.moving.last.y;
        layer.ctx.clearRect(0, 0, layer.width, layer.height);
        layer.ctx.drawImage(state.moving.base, dx, dy);
        layer.invalidate();
        state.moving.last = pt;
        draw();
      }
      return;
    }
    if (['brush', 'eraser', 'airbrush'].includes(state.tool)) {
      if (state.tool === 'airbrush') strokeSegment(state.last, pt, state.flow);
      else strokeSegment(state.last, pt);
      state.last = pt;
      draw();
    } else if (state.tool === 'blur') {
      blurAt(pt, state.size);
      draw();
    } else if (state.tool === 'smudge') {
      smudgeAt(state.last, pt, state.opacity);
      state.last = pt;
      draw();
    } else if (state.tool === 'clone') {
      if (state.cloneSnapshot && state.cloneAnchor && state.cloneSource) {
        const offX = pt.x - state.cloneAnchor.x;
        const offY = pt.y - state.cloneAnchor.y;
        state.cloneCurrentSource = {
          x: state.cloneSource.x + offX,
          y: state.cloneSource.y + offY,
        };
        cloneAt(pt, state.cloneCurrentSource, state.cloneSnapshot);
        draw();
      }
    } else if (['line', 'rect', 'ellipse'].includes(state.tool)) {
      const end = constrainedPoint(state.start, pt, e.shiftKey);
      drawShapePreview(state.start, end);
    } else if (state.tool === 'select') {
      const x = Math.min(state.start.x, pt.x), y = Math.min(state.start.y, pt.y);
      const w = Math.abs(pt.x - state.start.x), h = Math.abs(pt.y - state.start.y);
      state.selection = { x, y, w, h };
      draw();
    } else if (state.tool === 'lasso') {
      if (state.lassoPoints) {
        const prev = state.lassoPoints[state.lassoPoints.length - 1];
        if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) >= 1.5) {
          state.lassoPoints.push({ x: pt.x, y: pt.y });
          state.last = pt;
          draw();
        }
      }
    } else if (state.tool === 'crop') {
      const x = Math.max(0, Math.min(state.start.x, pt.x));
      const y = Math.max(0, Math.min(state.start.y, pt.y));
      const w = Math.min(editor.width, Math.abs(pt.x - state.start.x));
      const h = Math.min(editor.height, Math.abs(pt.y - state.start.y));
      state.cropRect = { x, y, w, h };
      draw();
    } else if (state.tool === 'gradient') {
      draw();
      viewCtx.save();
      const a = state.start, b = pt, z = editor.zoom;
      const grad = viewCtx.createLinearGradient(a.x * z, a.y * z, b.x * z, b.y * z);
      grad.addColorStop(0, state.fg);
      grad.addColorStop(1, state.bg);
      viewCtx.globalAlpha = state.opacity * 0.6;
      viewCtx.fillStyle = grad;
      viewCtx.fillRect(0, 0, editor.width * z, editor.height * z);
      viewCtx.restore();
    }
  }

  // ---- Lasso / magic wand selection ----
  function finishLasso() {
    const pts = state.lassoPoints;
    if (!pts || pts.length < 3) {
      clearSelectionState();
      return;
    }
    // Build a region mask from the polygon so non-rectangular selections
    // (and AI inpainting via setSelection bbox) work correctly.
    const region = buildRegionFromPolygon(pts, editor.width, editor.height);
    state.wandRegion = region;
    state.selection = region.bbox;
    editor.setSelection(region.bbox);
    // Keep the outline visible but stop accumulating points.
    state.lassoPoints = null;
    state.last = null;
    state.start = null;
    state.drawing = false;
    announceSelection(region.bbox);
    draw();
  }

  // Rasterise a polygon into a selection mask (canvas + tight bbox).
  function buildRegionFromPolygon(pts, w, h) {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const cctx = canvas.getContext('2d');
    // Full-alpha mask: it doubles as the region clip, and `destination-in`
    // would scale the painted opacity down if the mask itself were translucent.
    // The translucent look is applied at draw time instead.
    cctx.fillStyle = 'rgb(16,185,129)';
    cctx.beginPath();
    cctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) cctx.lineTo(pts[i].x, pts[i].y);
    cctx.closePath();
    cctx.fill();
    let minX = w, minY = h, maxX = 0, maxY = 0;
    for (const p of pts) {
      if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    }
    minX = Math.max(0, Math.floor(minX));
    minY = Math.max(0, Math.floor(minY));
    maxX = Math.min(w, Math.ceil(maxX));
    maxY = Math.min(h, Math.ceil(maxY));
    return { canvas, bbox: { x: minX, y: minY, w: Math.max(0, maxX - minX), h: Math.max(0, maxY - minY) } };
  }

  // Flood-select contiguous (or, when not contiguous, global) colour region
  // from the composited image at the clicked point — the classic magic wand.
  function applyMagicWand(pt, { contiguous = true, tolerance = 24, restrictToSelection = false } = {}) {
    if (!editor) return;
    const src = editor.compositeFull ? editor.compositeFull() : editor.composite();
    const w = editor.width, h = editor.height;
    const x = Math.floor(pt.x), y = Math.floor(pt.y);
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    const sc = document.createElement('canvas');
    sc.width = w; sc.height = h;
    const sctx = sc.getContext('2d');
    sctx.drawImage(src, 0, 0);
    let data;
    try {
      data = sctx.getImageData(0, 0, w, h).data;
    } catch (err) {
      console.warn('[wand] cannot sample the composite:', err);
      announce('Cannot sample this image (cross-origin pixels).');
      return;
    }
    const idx = (y * w + x) * 4;
    const sr = data[idx], sg = data[idx + 1], sb = data[idx + 2], sa = data[idx + 3];
    const match = (p) => {
      const i = p * 4;
      return Math.abs(data[i] - sr) <= tolerance && Math.abs(data[i + 1] - sg) <= tolerance &&
        Math.abs(data[i + 2] - sb) <= tolerance && Math.abs(data[i + 3] - sa) <= tolerance;
    };

    const mask = document.createElement('canvas');
    mask.width = w; mask.height = h;
    const mctx = mask.getContext('2d');
    const out = mctx.createImageData(w, h);
    const od = out.data;
    let minX = w, minY = h, maxX = -1, maxY = -1;

    floodSelect({
      w, h, seedX: x, seedY: y, match, contiguous,
      bounds: restrictToSelection ? selectionBounds() : null,
      paint: (p) => {
        const i = p * 4;
        // Opaque mask pixels — see buildRegionFromPolygon for why.
        od[i] = 16; od[i + 1] = 185; od[i + 2] = 129; od[i + 3] = 255;
        const px = p % w, py = (p - px) / w;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      },
    });

    if (maxX < 0) {
      clearSelectionState();
      announce('Nothing to select there — try a higher tolerance.');
      return;
    }
    mctx.putImageData(out, 0, 0);
    const bbox = { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 };
    state.wandRegion = { canvas: mask, bbox };
    state.selection = bbox;
    editor.setSelection(bbox);
    announceSelection(bbox);
    draw();
  }


  function pointerUp(e) {
    if (!editor) return;
    if (state.panning) { state.panning = false; updateCursor(); return; }
    if (!state.drawing) return;
    state.drawing = false;
    const pt = toImage(e.clientX, e.clientY);
    if (state.tool === 'move' && state.moving) {
      editor.commit('Move layer');
      state.moving = null;
    } else if (['brush', 'eraser', 'airbrush'].includes(state.tool)) {
      const label = state.maskMode ? 'Mask paint'
        : state.tool === 'eraser' ? 'Erase'
        : state.tool === 'airbrush' ? 'Airbrush' : 'Brush';
      editor.commit(label);
    } else if (['line', 'rect', 'ellipse'].includes(state.tool)) {
      commitShape(state.start, constrainedPoint(state.start, pt, e.shiftKey));
      editor.commit(state.tool);
    } else if (state.tool === 'gradient') {
      commitGradient(state.start, pt);
      editor.commit('Gradient');
    } else if (state.tool === 'blur') {
      editor.commit('Blur');
    } else if (state.tool === 'smudge') {
      editor.commit('Smudge');
    } else if (state.tool === 'clone') {
      editor.commit('Clone stamp');
      state.cloneSnapshot = null;
      state.cloneAnchor = null;
      state.cloneCurrentSource = null;
    } else if (state.tool === 'select') {
      if (!state.selection || state.selection.w < 2 || state.selection.h < 2) {
        clearSelectionState();
      } else {
        state.wandRegion = null;
        state.selection = {
          x: Math.round(state.selection.x), y: Math.round(state.selection.y),
          w: Math.round(state.selection.w), h: Math.round(state.selection.h),
        };
        editor.setSelection(state.selection);
        announceSelection(state.selection);
      }
    } else if (state.tool === 'lasso') {
      finishLasso();
    } else if (state.tool === 'crop') {
      if (state.cropRect && state.cropRect.w >= 8 && state.cropRect.h >= 8) {
        editor.crop(state.cropRect);
        fit();
      }
      state.cropRect = null;
    }
    state.last = null;
    state.start = null;
    draw();
  }

  // Which control groups each tool actually consumes. Anything not listed stays
  // hidden, so selection tools no longer advertise a brush Size or Opacity they
  // have no use for. `textOpts` is intentionally absent: the live text overlay
  // superseded those inputs, so they stay retired.
  const TOOL_CAPS = {
    brush:    { size: 1, opacity: 1, hardness: 1 },
    eraser:   { size: 1, opacity: 1, hardness: 1 },
    airbrush: { size: 1, opacity: 1, hardness: 1, flow: 1 },
    line:     { size: 1, opacity: 1 },
    rect:     { size: 1, opacity: 1, shapeFill: 1 },
    ellipse:  { size: 1, opacity: 1, shapeFill: 1 },
    gradient: { opacity: 1, gradType: 1 },
    blur:     { size: 1, opacity: 1 },
    smudge:   { size: 1, opacity: 1 },
    clone:    { size: 1, opacity: 1, cloneHint: 1 },
    fill:     { tolerance: 1 },
    wand:     { tolerance: 1 },
  };

  // Tools that neither paint nor tint anything, so the color swatch is noise.
  const COLORLESS_TOOLS = new Set(['wand', 'select', 'lasso', 'move', 'crop', 'hand']);

  // ---- Cursors ---------------------------------------------------------------
  // The canvas hard-coded `cursor:crosshair`, so every tool felt identical. Each
  // tool now carries its own glyph, and paint tools get a ring whose radius
  // tracks the true on-screen brush size (size/2 × zoom) so aiming is honest.
  function svgCursor(svg, hotX, hotY) {
    return `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${hotX} ${hotY}, crosshair`;
  }

  // Draw the glyph twice — a wide black pass beneath a thin white one — so the
  // cursor stays legible over both light and dark regions of an image.
  function glyph(body, w = 24, h = 24) {
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" fill="none" stroke-linecap="round" stroke-linejoin="round">` +
      `<g stroke="#000" stroke-width="4">${body}</g><g stroke="#fff" stroke-width="1.6">${body}</g></svg>`;
  }

  const PIXEL_TOOLS = new Set(['brush', 'eraser', 'airbrush', 'blur', 'smudge', 'clone']);

  const TOOL_CURSORS = {
    fill: svgCursor(glyph('<path d="M11 3l7 7-7 7-7-7 7-7z"/><path d="M18 16c1.2 1.6 1.8 2.6 1.8 3.3a1.8 1.8 0 0 1-3.6 0c0-.7.6-1.7 1.8-3.3z"/>'), 5, 19),
    wand: svgCursor(glyph('<path d="M4 20L14 10"/><path d="M15 4l.9 2.4 2.4.9-2.4.9-.9 2.4-.9-2.4L11.7 7.3l2.4-.9z"/>'), 4, 20),
    lasso: svgCursor(glyph('<path d="M20 9c0-3.3-3.6-6-8-6S4 5.7 4 9s3.6 6 8 6c1.2 0 2 .8 2 2s-1.6 2-2 3" stroke-dasharray="3 2"/>'), 12, 12),
    select: svgCursor(glyph('<rect x="4" y="4" width="16" height="16" stroke-dasharray="3 2"/>'), 4, 4),
    crop: svgCursor(glyph('<path d="M7 2v15h15M2 7h15v15"/>'), 7, 7),
    move: svgCursor(glyph('<path d="M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3"/>'), 12, 12),
    picker: svgCursor(glyph('<path d="M17 3l4 4-3 3-4-4 3-3zM14 6L5 15v4h4l9-9"/>'), 5, 19),
    gradient: svgCursor(glyph('<rect x="3" y="3" width="18" height="18"/><path d="M3 21L21 3"/>'), 12, 12),
    text: 'text',
    hand: 'grab',
  };

  function brushRingCursor(tool, screenRadius) {
    const r = Math.max(3, Math.min(160, Math.round(screenRadius)));
    const box = r * 2 + 6;
    const c = box / 2;
    const dash = tool === 'eraser' ? ' stroke-dasharray="4 3"' : '';
    const body = `<circle cx="${c}" cy="${c}" r="${r}"${dash}/>`;
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${box}" height="${box}" viewBox="0 0 ${box} ${box}" fill="none">` +
      `<g stroke="#000" stroke-opacity="0.75" stroke-width="3">${body}</g>` +
      `<g stroke="#fff" stroke-width="1.4">${body}</g></svg>`;
    return svgCursor(svg, Math.round(c), Math.round(c));
  }

  // Recompute the canvas cursor. Cheap and idempotent: the data URI is only
  // rebuilt when the tool, pan state or the rounded on-screen brush radius
  // actually changes, so calling it from draw() on every frame is fine.
  let cursorKey = '';
  function updateCursor() {
    if (!view) return;
    const zoom = editor ? editor.zoom : 1;
    const radius = PIXEL_TOOLS.has(state.tool) ? (state.size / 2) * zoom : 0;
    const key = [
      state.tool,
      state.panning ? 'drag' : state.spaceDown ? 'pan' : 'idle',
      PIXEL_TOOLS.has(state.tool) ? Math.round(Math.min(160, radius)) : 0,
    ].join('|');
    if (key === cursorKey) return;
    cursorKey = key;
    let cursor;
    if (state.panning) cursor = 'grabbing';
    else if (state.spaceDown) cursor = 'grab';
    else if (PIXEL_TOOLS.has(state.tool)) cursor = brushRingCursor(state.tool, radius);
    else cursor = TOOL_CURSORS[state.tool] || 'default';
    view.style.cursor = cursor;
  }

  function applyToolOptions(name) {
    const caps = TOOL_CAPS[name] || {};
    const groups = [
      ['optSizeGroup', !!caps.size],
      ['optOpacityGroup', !!caps.opacity],
      ['optHardnessGroup', !!caps.hardness],
      ['airbrushOpts', !!caps.flow],
      ['fillOpts', !!caps.tolerance],
      ['shapeOpts', !!caps.shapeFill],
      ['gradientOpts', !!caps.gradType],
      ['cloneOpts', !!caps.cloneHint],
      ['cbSizeGroup', !!caps.size],
      ['cbTolGroup', !!caps.tolerance],
    ];
    for (const [id, on] of groups) {
      const el = document.getElementById(id);
      if (el) el.style.display = on ? 'flex' : 'none';
    }
    const colorInput = document.getElementById('cbColor');
    if (colorInput) colorInput.style.display = COLORLESS_TOOLS.has(name) ? 'none' : '';
    updateCursor();
  }

  function setTool(name) {
    if (state.tool === 'text' && name !== 'text' && textOverlayEl && !textOverlayEl.hidden) {
      cancelText();
    }
    if (state.tool === 'clone' && name !== 'clone') {
      state.cloneSnapshot = null;
      state.cloneAnchor = null;
      state.cloneCurrentSource = null;
    }
    // Leaving lasso/wand tools discards the in-progress region highlight.
    if (state.tool === 'lasso' && name !== 'lasso') { state.lassoPoints = null; }
    if (state.tool === 'wand' && name !== 'wand') { state.wandRegion = null; }
    state.tool = name;
    state.cropRect = null;
    document.querySelectorAll('.tool[data-tool]').forEach(b => b.classList.toggle('active', b.dataset.tool === name));
    applyToolOptions(name);
    const label = name.charAt(0).toUpperCase() + name.slice(1);
    const cbToolName = document.getElementById('cbToolName');
    if (cbToolName) cbToolName.textContent = label;
    const optToolName = document.getElementById('optToolName');
    if (optToolName) optToolName.textContent = label;
    if (editor) draw();
  }

  function setMaskMode(on) {
    state.maskMode = on;
    const btn = document.getElementById('toolMask');
    if (btn) btn.classList.toggle('active', on);
    for (const id of ['cbClearMask', 'cbInvertMask', 'cbShowMask']) {
      const el = document.getElementById(id);
      if (el) el.hidden = !on;
    }
    if (editor) draw();
  }

  function zoomBy(factor) {
    if (!editor) return;
    const newZoom = Math.min(8, Math.max(0.05, editor.zoom * factor));
    const cx = stageWrap.clientWidth / 2, cy = stageWrap.clientHeight / 2;
    const imgX = (cx - editor.panX) / editor.zoom;
    const imgY = (cy - editor.panY) / editor.zoom;
    editor.zoom = newZoom;
    editor.panX = cx - imgX * newZoom;
    editor.panY = cy - imgY * newZoom;
    draw();
  }

  function fit() {
    if (!editor) return;
    editor.zoom = fitZoom();
    centerPan();
    draw();
  }

  // ---- Wiring ----
  function bind(ed) {
    setEditor(ed);
    view.addEventListener('pointerdown', pointerDown);
    view.addEventListener('pointermove', pointerMove);
    view.addEventListener('pointerup', pointerUp);
    view.addEventListener('pointercancel', pointerUp);

    if (contextbar) contextbar.hidden = false;
    applyToolOptions(state.tool);

    document.querySelectorAll('.tool[data-tool]').forEach(b => {
      b.addEventListener('click', () => {
        if (state.maskMode && !['brush', 'eraser', 'airbrush'].includes(b.dataset.tool)) setMaskMode(false);
        setTool(b.dataset.tool);
      });
    });
    document.getElementById('toolMask')?.addEventListener('click', () => {
      setMaskMode(!state.maskMode);
      if (state.maskMode) setTool('brush');
    });

    document.getElementById('zoomIn')?.addEventListener('click', () => zoomBy(1.2));
    document.getElementById('zoomOut')?.addEventListener('click', () => zoomBy(1 / 1.2));
    document.getElementById('zoomFit')?.addEventListener('click', fit);
    document.getElementById('cbClearMask')?.addEventListener('click', () => {
      editor.clearMask(); draw();
    });
    document.getElementById('cbInvertMask')?.addEventListener('click', () => {
      editor.invertMask(); draw();
    });
    document.getElementById('cbShowMask')?.addEventListener('click', (e) => {
      state.showMask = !state.showMask;
      e.target.textContent = state.showMask ? 'Hide mask' : 'Show mask';
      draw();
    });

    // Symmetry
    document.getElementById('symmetrySelect')?.addEventListener('change', (e) => {
      state.symmetry = e.target.value;
      draw();
    });

    // Brush sliders
    const size = document.getElementById('brushSize');
    size?.addEventListener('input', () => {
      state.size = +size.value;
      document.getElementById('brushSizeVal').textContent = size.value;
      const cbSize = document.getElementById('cbSize');
      if (cbSize) cbSize.value = size.value;
      updateCursor();
    });
    const opacity = document.getElementById('brushOpacity');
    opacity?.addEventListener('input', () => {
      state.opacity = +opacity.value / 100;
      document.getElementById('brushOpacityVal').textContent = opacity.value + '%';
    });
    const hardness = document.getElementById('brushHardness');
    hardness?.addEventListener('input', () => {
      state.hardness = +hardness.value / 100;
      document.getElementById('brushHardnessVal').textContent = hardness.value + '%';
    });
    const flow = document.getElementById('brushFlow');
    flow?.addEventListener('input', () => {
      state.flow = +flow.value / 100;
      const el = document.getElementById('brushFlowVal');
      if (el) el.textContent = flow.value + '%';
    });
    document.getElementById('cbSize')?.addEventListener('input', (e) => {
      state.size = Math.max(1, Math.min(400, +e.target.value || 1));
      if (size) size.value = state.size;
      document.getElementById('brushSizeVal').textContent = state.size;
      updateCursor();
    });
    // Tolerance is shared by the bucket and the wand, and mirrored into the
    // floating context bar so the control is where the user is actually looking.
    const fillTol = document.getElementById('fillTol');
    const cbTol = document.getElementById('cbTol');
    function setTolerance(value) {
      const v = Math.max(0, Math.min(255, Math.round(value)));
      state.fillTol = v;
      state.wandTol = v;
      if (fillTol) fillTol.value = v;
      if (cbTol) cbTol.value = v;
      const label = document.getElementById('fillTolVal');
      if (label) label.textContent = String(v);
    }
    fillTol?.addEventListener('input', () => setTolerance(+fillTol.value));
    cbTol?.addEventListener('input', () => setTolerance(+cbTol.value));
    document.getElementById('shapeFill')?.addEventListener('change', (e) => {
      state.shapeFill = e.target.checked;
    });
    document.getElementById('gradType')?.addEventListener('change', (e) => {
      state.gradType = e.target.value;
    });

    // Color pickers
    const fg = document.getElementById('colorFg');
    const bg = document.getElementById('colorBg');
    fg?.addEventListener('input', () => { state.fg = fg.value; syncColorInputs(); });
    bg?.addEventListener('input', () => { state.bg = bg.value; });
    document.getElementById('cbColor')?.addEventListener('input', (e) => {
      state.fg = e.target.value; syncColorInputs();
    });
    document.getElementById('swapColors')?.addEventListener('click', () => {
      [state.fg, state.bg] = [state.bg, state.fg];
      syncColorInputs();
    });

    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
      if (e.target.matches('input,textarea,select')) return;
      if (e.code === 'Space') { state.spaceDown = true; updateCursor(); }
      if (e.ctrlKey || e.metaKey) {
        if (e.key === 'z') { e.preventDefault(); (e.shiftKey ? editor.redo() : editor.undo()); }
        if (e.key === 'y') { e.preventDefault(); editor.redo(); }
        if (e.key === 'a') { e.preventDefault(); selectAll(); }
        if (e.key === 'd') { e.preventDefault(); clearSelectionState(); }
        if (e.key === 'c') { e.preventDefault(); copySelectionContent(); }
        if (e.key === 'x') { e.preventDefault(); cutSelectionContent(); }
        if (e.key === 'v') { e.preventDefault(); pasteClipboardContent(); }
        return;
      }
      const map = {
        b: 'brush', e: 'eraser', f: 'fill', l: 'line', r: 'rect', o: 'ellipse',
        i: 'picker', g: 'gradient', m: 'select', q: 'lasso', w: 'wand', v: 'move', c: 'crop',
        h: 'hand', t: 'text', a: 'airbrush', u: 'blur', k: 'smudge', s: 'clone',
      };
      if (map[e.key.toLowerCase()]) { setTool(map[e.key.toLowerCase()]); }
      if (e.key === 'x') { [state.fg, state.bg] = [state.bg, state.fg]; syncColorInputs(); }
      if (e.key === 'Escape') { clearSelectionState(); }
      if (e.key === 'Delete' || e.key === 'Backspace') {
        // Must clear only the selected PIXELS. Using the bbox here deleted the
        // whole rectangle, wiping content outside an irregular region.
        if (eraseSelectionContent()) {
          editor.commit('Delete selection');
          draw();
        }
      }
    });
    document.addEventListener('keyup', (e) => {
      if (e.code === 'Space') { state.spaceDown = false; updateCursor(); }
    });

    window.addEventListener('resize', () => { if (editor) fit(); });

    // Palette + recent colors
    const palette = document.getElementById('palette');
    const colors = ['#000000','#ffffff','#ef4444','#f97316','#f59e0b','#84cc16','#10b981','#06b6d4',
                    '#3b82f6','#6366f1','#8b5cf6','#d946ef','#ec4899','#f43f5e','#78716c','#64748b',
                    '#1e293b','#334155','#94a3b8','#cbd5e1','#fca5a5','#fcd34d','#6ee7b7','#a5b4fc'];
    if (palette) {
      colors.forEach(c => {
        const sw = document.createElement('button');
        sw.className = 'swatch';
        sw.style.background = c;
        sw.title = c;
        sw.addEventListener('click', () => { state.fg = c; syncColorInputs(); });
        palette.appendChild(sw);
      });
    }

    const recentHost = document.getElementById('recentColors');
    const recent = [];
    function addRecent(c) {
      if (!recentHost) return;
      if (recent[0] === c) return;
      const at = recent.indexOf(c);
      if (at >= 0) recent.splice(at, 1);
      recent.unshift(c);
      if (recent.length > 8) recent.pop();
      recentHost.replaceChildren();
      recent.forEach(color => {
        const sw = document.createElement('button');
        sw.className = 'swatch';
        sw.style.background = color;
        sw.style.width = '22px';
        sw.style.height = '22px';
        sw.style.flex = 'none';
        sw.title = color;
        sw.addEventListener('click', () => { state.fg = color; syncColorInputs(); });
        recentHost.appendChild(sw);
      });
    }
    window.__oigAddRecentColor = addRecent;

    const hexInput = document.getElementById('hexInput');
    const hexApply = document.getElementById('hexApply');
    function applyHex() {
      if (!hexInput) return;
      let v = hexInput.value.trim();
      if (!v.startsWith('#')) v = '#' + v;
      if (/^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(v)) {
        state.fg = v;
        syncColorInputs();
      } else {
        hexInput.value = state.fg;
      }
    }
    hexApply?.addEventListener('click', applyHex);
    hexInput?.addEventListener('keydown', (e) => { if (e.key === 'Enter') applyHex(); });

    function syncColorInputs() {
      if (fg) fg.value = state.fg;
      const cb = document.getElementById('cbColor');
      if (cb) cb.value = state.fg;
      if (hexInput) hexInput.value = state.fg;
      if (window.__oigAddRecentColor) window.__oigAddRecentColor(state.fg);
    }
    syncColorInputs();
    window.addEventListener('oig:color', (e) => { state.fg = e.detail.fg; syncColorInputs(); });

    window.EditorView = {
      draw, fit, zoomBy, setTool, setMaskMode,
      selectAll, clearSelection: clearSelectionState,
      copySelection: copySelectionContent,
      cutSelection: cutSelectionContent,
      pasteClipboard: pasteClipboardContent,
      eraseSelection: eraseSelectionContent,
    };
  }

  window.EditorView = window.EditorView || {};
  window.EditorView.bind = bind;
})();
