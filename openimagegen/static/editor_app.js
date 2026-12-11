
'use strict';

// OpenImageGen Editor — application bootstrap.
// Instantiates the document model, wires top-bar actions, tool/color/layer
// panels, canvas modals, keyboard undo/redo, and boots the AI bridge.

(() => {
  const editor = new window.Editor();
  window.__editor = editor;

  const els = {
    layersList: document.getElementById('layersList'),
    layerName: document.getElementById('layerName'),
    layerOpacity: document.getElementById('layerOpacity'),
    layerOpacityVal: document.getElementById('layerOpacityVal'),
    layerBlend: document.getElementById('layerBlend'),
    canvasSize: document.getElementById('canvasSize'),
    newModal: document.getElementById('newModal'),
    resizeModal: document.getElementById('resizeModal'),
    historyList: document.getElementById('historyList'),
    fileInput: document.getElementById('fileInput'),
    layerLock: document.getElementById('layerLock'),
  };

  const toast = (...args) => (window.EditorAI?.toast ? window.EditorAI.toast(...args) : undefined);

  // ---- Layers panel ----
  function renderLayers() {
    if (!els.layersList) return;
    els.layersList.replaceChildren();
    // Render top-most (last array item) first.
    const ordered = [...editor.layers].reverse();
    ordered.forEach(layer => {
      const row = document.createElement('div');
      row.className = 'layer' + (layer.id === editor.activeId ? ' active' : '') + (layer.locked ? ' locked' : '');
      row.draggable = true;
      row.dataset.layerId = layer.id;
      row.addEventListener('click', () => editor.setActive(layer.id));

      row.addEventListener('dragstart', (e) => {
        e.dataTransfer.setData('text/plain', layer.id);
        row.classList.add('dragging');
      });
      row.addEventListener('dragend', () => row.classList.remove('dragging'));
      row.addEventListener('dragover', (e) => { e.preventDefault(); row.classList.add('drag-over'); });
      row.addEventListener('dragleave', () => row.classList.remove('drag-over'));
      row.addEventListener('drop', (e) => {
        e.preventDefault();
        row.classList.remove('drag-over');
        const fromId = e.dataTransfer.getData('text/plain');
        if (!fromId || fromId === layer.id) return;
        const from = editor.layers.findIndex(l => l.id === fromId);
        const to = editor.layers.findIndex(l => l.id === layer.id);
        if (from < 0 || to < 0) return;
        editor.reorderLayer(from, to);
      });

      const thumb = document.createElement('img');
      thumb.className = 'layer-thumb';
      thumb.src = layer.thumb();
      thumb.alt = '';

      const info = document.createElement('div');
      info.className = 'layer-info';
      const name = document.createElement('div');
      name.className = 'layer-name';
      name.textContent = layer.name;
      const meta = document.createElement('div');
      meta.className = 'layer-meta';
      meta.textContent = `${Math.round(layer.opacity * 100)}% · ${layer.blend}`;
      info.append(name, meta);

      const actions = document.createElement('div');
      actions.className = 'layer-actions';
      const toggle = document.createElement('button');
      toggle.type = 'button';
      toggle.textContent = layer.visible ? '👁' : '🚫';
      toggle.className = layer.visible ? 'on' : '';
      toggle.title = 'Toggle visibility';
      toggle.addEventListener('click', (event) => {
        event.stopPropagation();
        layer.visible = !layer.visible;
        editor.commit('Toggle layer');
      });
      actions.appendChild(toggle);

      row.append(thumb, info, actions);
      els.layersList.appendChild(row);
    });
    syncLayerPanel();
  }

  function syncLayerPanel() {
    const layer = editor.active;
    if (!layer) return;
    if (els.layerName) els.layerName.value = layer.name;
    if (els.layerOpacity) els.layerOpacity.value = Math.round(layer.opacity * 100);
    if (els.layerOpacityVal) els.layerOpacityVal.textContent = Math.round(layer.opacity * 100) + '%';
    if (els.layerBlend) els.layerBlend.value = layer.blend;
    if (els.layerLock) els.layerLock.textContent = layer.locked ? '🔓 Unlock' : '🔒 Lock';
    const countBadge = document.getElementById('layerCount');
    if (countBadge) countBadge.textContent = String(editor.layers.length);
    const title = document.getElementById('docTitle');
    if (title) title.textContent = `${editor.width} × ${editor.height}`;
  }

  // ---- History panel ----
  // Renders the linear undo timeline as a clickable list. Clicking any row jumps
  // the document to that exact state — backward (undo) or forward (redo) — while
  // the undo/redo arrow buttons remain available for one-step moves.
  function renderHistory() {
    if (!els.historyList) return;
    els.historyList.replaceChildren();
    const badge = document.getElementById('historyBadge');
    const entries = editor.historyEntries ? editor.historyEntries() : [];
    const pastCount = entries.filter(e => e.past).length;
    const futureCount = entries.filter(e => e.future).length;
    if (badge) badge.textContent = `${pastCount}↶ · ${futureCount}↷`;

    if (!entries.length) {
      const empty = document.createElement('div');
      empty.className = 'history-row empty';
      empty.textContent = 'No history yet';
      els.historyList.appendChild(empty);
      return;
    }

    // Newest-first so the most recent actions sit at the top of the panel.
    [...entries].reverse().forEach(entry => {
      const row = document.createElement('div');
      row.className = 'history-row';
      row.style.display = 'flex';
      row.style.alignItems = 'center';
      row.style.gap = '7px';
      row.style.cursor = entry.active ? 'default' : 'pointer';

      const marker = document.createElement('span');
      marker.textContent = entry.active ? '●' : entry.future ? '○' : '·';
      marker.style.flex = '0 0 auto';
      marker.style.fontSize = '10px';
      marker.style.color = entry.active ? 'var(--accent)'
        : entry.future ? 'var(--text-tertiary)' : 'var(--text-secondary)';

      const labelSpan = document.createElement('span');
      labelSpan.textContent = entry.label;
      labelSpan.style.flex = '1';
      labelSpan.style.overflow = 'hidden';
      labelSpan.style.textOverflow = 'ellipsis';
      labelSpan.style.whiteSpace = 'nowrap';
      row.append(marker, labelSpan);

      if (entry.active) {
        row.style.color = 'var(--accent)';
        row.style.fontWeight = '700';
        row.style.background = 'var(--panel-3)';
        row.title = 'Current state';
      } else if (entry.future) {
        row.style.opacity = '.55';
        row.title = 'Redoable step · click to jump forward here';
      } else {
        row.title = 'Click to jump back to this state';
      }

      if (!entry.active) {
        row.addEventListener('click', () => {
          editor.jumpToHistory(entry.index);
          window.EditorView?.draw();
        });
      }
      els.historyList.appendChild(row);
    });
  }

  // ---- Blend mode options ----
  if (els.layerBlend && window.BLEND_MODES) {
    els.layerBlend.replaceChildren();
    const friendly = {
      'source-over': 'Normal', 'multiply': 'Multiply', 'screen': 'Screen', 'overlay': 'Overlay',
      'darken': 'Darken', 'lighten': 'Lighten', 'color-dodge': 'Color dodge',
      'color-burn': 'Color burn', 'soft-light': 'Soft light', 'hard-light': 'Hard light',
      'difference': 'Difference', 'exclusion': 'Exclusion', 'hue': 'Hue',
      'saturation': 'Saturation', 'color': 'Color', 'luminosity': 'Luminosity',
    };
    window.BLEND_MODES.forEach(mode => {
      const opt = document.createElement('option');
      opt.value = mode;
      opt.textContent = friendly[mode] || mode;
      els.layerBlend.appendChild(opt);
    });
  }

  // Layer inputs
  els.layerName?.addEventListener('change', () => {
    const layer = editor.active;
    if (layer) { layer.name = els.layerName.value; editor.commit('Rename layer'); }
  });
  els.layerOpacity?.addEventListener('input', () => {
    const layer = editor.active;
    if (!layer) return;
    layer.opacity = +els.layerOpacity.value / 100;
    if (els.layerOpacityVal) els.layerOpacityVal.textContent = els.layerOpacity.value + '%';
    window.EditorView?.draw();
  });
  els.layerOpacity?.addEventListener('change', () => editor.commit('Layer opacity'));
  els.layerBlend?.addEventListener('change', () => {
    const layer = editor.active;
    if (layer) { layer.blend = els.layerBlend.value; editor.commit('Layer blend'); }
  });

  document.getElementById('layerAdd')?.addEventListener('click', () => editor.addLayer());
  document.getElementById('layerDup')?.addEventListener('click', () => editor.duplicateLayer());
  document.getElementById('layerDel')?.addEventListener('click', () => editor.deleteLayer());
  document.getElementById('layerClear')?.addEventListener('click', () => editor.clearLayer());
  document.getElementById('layerMerge')?.addEventListener('click', () => editor.mergeDown());
  document.getElementById('layerFlatten')?.addEventListener('click', () => editor.flattenAll());
  document.getElementById('layerUp')?.addEventListener('click', () => editor.moveLayer('up'));
  document.getElementById('layerDown')?.addEventListener('click', () => editor.moveLayer('down'));
  document.getElementById('layerTop')?.addEventListener('click', () => editor.moveLayerToTop());
  document.getElementById('layerBottom')?.addEventListener('click', () => editor.moveLayerToBottom());
  els.layerLock?.addEventListener('click', () => {
    const layer = editor.active;
    if (!layer) return;
    layer.locked = !layer.locked;
    editor.commit('Toggle lock');
  });
  document.getElementById('layerMaskToggle')?.addEventListener('click', () => {
    document.getElementById('toolMask')?.click();
  });

  // ---- Selection panel ----
  document.getElementById('selAll')?.addEventListener('click', () => {
    if (window.EditorView?.selectAll) window.EditorView.selectAll();
    else editor.setSelection({ x: 0, y: 0, w: editor.width, h: editor.height });
  });
  // Clear the view-side overlay too, otherwise the tint/handles linger on the
  // canvas after the model thinks the selection is gone.
  document.getElementById('selNone')?.addEventListener('click', () => {
    if (window.EditorView?.clearSelection) window.EditorView.clearSelection();
    else editor.clearSelection();
  });
  document.getElementById('selInvert')?.addEventListener('click', () => {
    const sel = editor.selection;
    if (!sel) { editor.setSelection({ x: 0, y: 0, w: editor.width, h: editor.height }); return; }
    editor.clearSelection();
  });
  document.getElementById('selApplyAI')?.addEventListener('click', () => {
    const prompt = (document.getElementById('genPrompt')?.value || '').trim();
    if (!prompt) { toast('Enter a prompt first.', 'warn'); return; }
    if (!editor.selection) { toast('Make a selection first.', 'warn'); return; }
    const sel = editor.selection;
    const mask = window.makeCanvas(editor.width, editor.height);
    const mctx = mask.getContext('2d');
    mctx.fillStyle = '#fff';
    mctx.fillRect(sel.x, sel.y, sel.w, sel.h);
    const mctx2 = editor.maskCanvas.getContext('2d');
    mctx2.clearRect(0, 0, editor.width, editor.height);
    mctx2.drawImage(mask, 0, 0);
    window.EditorView.setMaskMode(true);
    window.EditorView.draw();
    document.getElementById('genMode').value = 'inpaint';
    document.getElementById('genbtn')?.click();
  });

  // ---- Inspector tabs ----
  document.querySelectorAll('.insp-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.insp-tab').forEach(t => t.classList.toggle('active', t === tab));
      document.querySelectorAll('.insp-pane').forEach(pane => {
        pane.classList.toggle('active', pane.dataset.pane === tab.dataset.pane);
      });
    });
  });

  // ---- Empty state: the create surface ----
  const emptyState = document.getElementById('empty-state');
  // Toggling the launcher also toggles the `landing` body class, which hides the
  // editor chrome (menu, tool rail, inspector, stage) until a document exists.
  function setEmptyState(visible) {
    if (emptyState) emptyState.classList.toggle('hidden', !visible);
    document.body.classList.toggle('landing', visible);
    if (!visible) {
      // Revealing the chrome changes the available canvas height.
      requestAnimationFrame(() => window.EditorView?.fit?.());
    }
  }
  function hideEmptyState() { setEmptyState(false); }
  // Both names are used throughout the module; define them consistently so the
  // create surface can actually be dismissed.
  window.__setEditorEmpty = setEmptyState;
  window.OIGHideEmptyState = hideEmptyState;

  const openNewModal = () => {
    if (els.newModal) els.newModal.hidden = false;
    requestAnimationFrame(() => document.getElementById('newW')?.focus());
  };
  document.getElementById('startNew')?.addEventListener('click', openNewModal);
  document.getElementById('startOpen')?.addEventListener('click', () => els.fileInput?.click());
  document.getElementById('startProjects')?.addEventListener('click', openProjectsModal);
  document.getElementById('startGenerate')?.addEventListener('click', () => {
    const genTab = document.querySelector('.insp-tab[data-pane="create"]');
    genTab?.click();
    document.getElementById('genPrompt')?.focus();
  });

  // Mirror the Adjust-pane sliders to the canonical options-bar controls.
  const mirror = [
    ['adjSize', 'brushSize', 'adjSizeVal', 'brushSizeVal'],
    ['adjOpacity', 'brushOpacity', 'adjOpacityVal', 'brushOpacityVal'],
    ['adjHardness', 'brushHardness', 'adjHardnessVal', 'brushHardnessVal'],
  ];
  mirror.forEach(([srcId, dstId, srcValId, dstValId]) => {
    const src = document.getElementById(srcId);
    src?.addEventListener('input', () => {
      const dst = document.getElementById(dstId);
      if (dst) { dst.value = src.value; dst.dispatchEvent(new Event('input', { bubbles: true })); }
      const sv = document.getElementById(srcValId);
      if (sv) sv.textContent = src.value + (srcId === 'adjSize' ? '' : '%');
    });
  });

  // ---- Menu bar dropdown behaviour ----
  document.querySelectorAll('.menu-item[data-menu]').forEach(item => {
    const trigger = item.querySelector('button');
    trigger?.addEventListener('click', (event) => {
      event.stopPropagation();
      const wasOpen = item.classList.contains('open');
      document.querySelectorAll('.menu-item.open').forEach(m => m.classList.remove('open'));
      if (!wasOpen) item.classList.add('open');
    });
  });
  document.addEventListener('click', () => {
    document.querySelectorAll('.menu-item.open').forEach(m => m.classList.remove('open'));
  });

  function closeMenus() {
    document.querySelectorAll('.menu-item.open').forEach(m => m.classList.remove('open'));
  }

  // ---- Project state ----
  const projectState = {
    id: null,            // current project id (null = unsaved)
    name: 'Untitled',
    dirty: false,
    autosaveTimer: null,
  };
  const projectNameInput = document.getElementById('projectName');
  if (projectNameInput) {
    projectNameInput.value = projectState.name;
    projectNameInput.addEventListener('input', () => {
      projectState.name = projectNameInput.value.trim() || 'Untitled';
      markDirty();
    });
  }

  function setStatusPill(text) {
    const pill = document.getElementById('statusPill');
    if (pill) pill.textContent = text;
  }
  function markDirty() {
    projectState.dirty = true;
    setStatusPill('Unsaved changes');
    scheduleAutosave();
  }
  function markSaved() {
    projectState.dirty = false;
    setStatusPill('Saved');
  }
  function scheduleAutosave() {
    clearTimeout(projectState.autosaveTimer);
    projectState.autosaveTimer = setTimeout(() => {
      if (projectState.dirty && projectState.id) autosaveProject();
    }, 4000);
  }
  async function autosaveProject() {
    if (!window.ProjectStore) return;
    try {
      const payload = window.ProjectStore.serialize(editor, projectState.name);
      await window.ProjectStore.save(projectState.id, payload);
      markSaved();
    } catch (error) {
      console.warn('Autosave failed:', error);
    }
  }

  async function saveProject(forceNew = false) {
    if (!window.ProjectStore) { toast('Project storage unavailable.', 'error'); return; }
    try {
      const payload = window.ProjectStore.serialize(editor, projectState.name);
      // Save-as-new, or if there is no id yet, creates a new project id.
      const id = forceNew ? null : projectState.id;
      const record = await window.ProjectStore.save(id, payload);
      projectState.id = record.id;
      projectState.name = record.name;
      if (projectNameInput) projectNameInput.value = record.name;
      markSaved();
      toast(`Project “${record.name}” saved.`, 'success', 2200);
    } catch (error) {
      toast(`Save failed: ${error.message}`, 'error', 7000);
    }
  }

  async function openProjectById(id) {
    try {
      const record = await window.ProjectStore.get(id);
      if (!record) { toast('Project not found.', 'error'); return; }
      await window.ProjectStore.apply(editor, record);
      projectState.id = record.id;
      projectState.name = record.name;
      if (projectNameInput) projectNameInput.value = record.name;
      markSaved();
      window.EditorView.fit();
      if (window.__setEditorEmpty) window.__setEditorEmpty(false);
      window.OIGHideEmptyState?.();
      renderLayers();
      renderHistory();
      toast(`Opened “${record.name}”.`, 'success', 2000);
    } catch (error) {
      toast(`Open failed: ${error.message}`, 'error', 7000);
    }
  }

  async function renderProjectsList() {
    const host = document.getElementById('projectsList');
    if (!host || !window.ProjectStore) return;
    host.replaceChildren();
    let projects = [];
    try { projects = await window.ProjectStore.list(); }
    catch (error) { host.textContent = `Could not load projects: ${error.message}`; return; }
    if (!projects.length) {
      const empty = document.createElement('div');
      empty.style.cssText = 'text-align:center;color:var(--text-tertiary);padding:24px;font-size:12px';
      empty.textContent = 'No saved projects yet. Use “Save” to create one.';
      host.appendChild(empty);
      return;
    }
    projects.forEach(record => {
      const row = document.createElement('div');
      row.className = 'layer';
      row.style.cursor = 'pointer';
      const info = document.createElement('div');
      info.className = 'layer-info';
      const name = document.createElement('div');
      name.className = 'layer-name';
      name.textContent = record.name;
      const meta = document.createElement('div');
      meta.className = 'layer-meta';
      const when = new Date(record.updatedAt || record.createdAt || Date.now()).toLocaleString();
      meta.textContent = `${record.width}×${record.height} · ${record.layers?.length || 0} layers · ${when}`;
      info.append(name, meta);
      const open = document.createElement('button');
      open.className = 'mini accent';
      open.textContent = 'Open';
      open.addEventListener('click', async (event) => {
        event.stopPropagation();
        const modal = document.getElementById('projectsModal');
        if (modal) modal.hidden = true;
        await openProjectById(record.id);
      });
      const del = document.createElement('button');
      del.className = 'mini';
      del.textContent = '🗑';
      del.title = 'Delete project';
      del.addEventListener('click', async (event) => {
        event.stopPropagation();
        if (!confirm(`Delete project “${record.name}”?`)) return;
        try {
          await window.ProjectStore.remove(record.id);
          if (projectState.id === record.id) { projectState.id = null; }
          await renderProjectsList();
          toast('Project deleted.', 'success', 1800);
        } catch (error) {
          toast(`Delete failed: ${error.message}`, 'error');
        }
      });
      row.append(info, open, del);
      row.addEventListener('click', () => open.click());
      host.appendChild(row);
    });
  }

  function openProjectsModal() {
    const modal = document.getElementById('projectsModal');
    if (!modal) return;
    modal.hidden = false;
    renderProjectsList();
  }

  // ---- Actions ----
  const exportPng = async () => {
    const blob = await editor.flattenBlob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${projectState.name || 'openimagegen-editor'}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };
  const openNew = () => { if (els.newModal) els.newModal.hidden = false; };
  const openFile = () => els.fileInput?.click();
  const goGraph = () => { window.location.href = '/workflow'; };
  const openResize = () => {
    if (!els.resizeModal) return;
    els.resizeModal.hidden = false;
    const rsW = document.getElementById('rsW');
    const rsH = document.getElementById('rsH');
    const rsScale = document.getElementById('rsScale');
    if (rsW) rsW.value = editor.width;
    if (rsH) rsH.value = editor.height;
    if (rsScale) rsScale.checked = false;
  };

  const bindAction = (id, fn) => document.getElementById(id)?.addEventListener('click', () => { closeMenus(); fn(); });

  // Top-bar buttons
  bindAction('btnUndo', () => editor.undo());
  bindAction('btnRedo', () => editor.redo());
  bindAction('btnExport', exportPng);
  bindAction('btnSaveProject', () => saveProject(false));
  bindAction('btnOpenProject', openProjectsModal);
  bindAction('btnWorkflow', goGraph);

  // File menu
  bindAction('mnNew', openNew);
  bindAction('mnOpen', openFile);
  bindAction('mnExport', exportPng);
  bindAction('mnHome', goGraph);
  bindAction('mnSettings', () => { window.location.href = '/settings'; });
  bindAction('mnSaveProject', () => saveProject(false));
  bindAction('mnOpenProject', openProjectsModal);
  bindAction('mnSaveAs', () => saveProject(true));

  // Edit menu
  bindAction('mnUndo', () => editor.undo());
  bindAction('mnRedo', () => editor.redo());
  // Route clipboard actions through the view when available so region (wand /
  // lasso) selections copy and cut only the selected pixels.
  bindAction('mnCut', () => {
    if (window.EditorView?.cutSelection) window.EditorView.cutSelection();
    else editor.cutSelection();
    renderLayers();
  });
  bindAction('mnCopy', () => {
    if (window.EditorView?.copySelection) window.EditorView.copySelection();
    else editor.copySelection();
  });
  bindAction('mnPaste', () => {
    if (window.EditorView?.pasteClipboard) window.EditorView.pasteClipboard();
    else editor.pasteClipboard();
  });

  // Image menu
  bindAction('mnResize', openResize);
  bindAction('mnFlatten', () => editor.flattenAll());

  // Layer menu
  bindAction('mnAddLayer', () => editor.addLayer());
  bindAction('mnDupLayer', () => editor.duplicateLayer());
  bindAction('mnMerge', () => editor.mergeDown());
  bindAction('mnDelLayer', () => editor.deleteLayer());

  // Select menu
  bindAction('mnSelAll', () => {
    if (window.EditorView?.selectAll) window.EditorView.selectAll();
    else editor.setSelection({ x: 0, y: 0, w: editor.width, h: editor.height });
  });
  bindAction('mnSelNone', () => {
    if (window.EditorView?.clearSelection) window.EditorView.clearSelection();
    else editor.clearSelection();
  });

  // ---- New canvas modal ----
  els.newModal?.querySelectorAll('[data-close]').forEach(btn => {
    btn.addEventListener('click', () => { els.newModal.hidden = true; });
  });
  els.newModal?.addEventListener('click', (e) => { if (e.target === els.newModal) els.newModal.hidden = true; });
  function createCanvasFromModal() {
    const w = Math.max(16, Math.min(4096, parseInt(document.getElementById('newW')?.value || '1024', 10) || 1024));
    const h = Math.max(16, Math.min(4096, parseInt(document.getElementById('newH')?.value || '1024', 10) || 1024));
    const bg = document.getElementById('newBg')?.value || 'transparent';
    try {
      editor.init(w, h, bg);
      // A brand-new canvas starts a fresh, unsaved project.
      projectState.id = null;
      projectState.name = 'Untitled';
      if (projectNameInput) projectNameInput.value = 'Untitled';
      renderLayers();
      renderHistory();
      window.EditorView.fit();
      // Make the effect unmistakable even when the new doc matches the old one.
      const title = document.getElementById('docTitle');
      if (title) title.textContent = `${w} × ${h}`;
      if (window.EditorView.setMaskMode) window.EditorView.setMaskMode(false);
      toast(`New ${w} × ${h} canvas created`, 'success', 2200);
    } catch (error) {
      toast(`Could not create canvas: ${error.message}`, 'error', 8000);
    } finally {
      // Always dismiss the modal and the create surface, even if init failed,
      // so the button never appears "dead".
      if (els.newModal) els.newModal.hidden = true;
      if (window.__setEditorEmpty) window.__setEditorEmpty(false);
    }
  }
  // Delegate the click on the modal so the handler survives any re-render of
  // its contents, and also bind directly as a fallback.
  els.newModal?.addEventListener('click', (event) => {
    if (event.target.closest('#newCreate')) {
      event.preventDefault();
      createCanvasFromModal();
    }
  });

  // ---- Resize modal apply ----
  els.resizeModal?.querySelectorAll('[data-close]').forEach(btn => {
    btn.addEventListener('click', () => { els.resizeModal.hidden = true; });
  });
  els.resizeModal?.addEventListener('click', (e) => { if (e.target === els.resizeModal) els.resizeModal.hidden = true; });
  document.getElementById('rsApply')?.addEventListener('click', () => {
    const w = parseInt(document.getElementById('rsW')?.value || String(editor.width), 10);
    const h = parseInt(document.getElementById('rsH')?.value || String(editor.height), 10);
    const scale = document.getElementById('rsScale')?.checked;
    if (scale) editor.scale(w, h);
    else editor.resize(w, h);
    window.EditorView.fit();
    if (els.resizeModal) els.resizeModal.hidden = true;
  });

  // ---- File open ----
  els.fileInput?.addEventListener('change', async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const bitmap = await createImageBitmap(file);
      editor.init(bitmap.width, bitmap.height, 'transparent');
      const base = editor.layers[0];
      base.ctx.drawImage(bitmap, 0, 0);
      base.invalidate();
      editor.commit('Open image');
      // Importing an image starts a fresh, unsaved project.
      projectState.id = null;
      projectState.name = file.name.replace(/\.[^.]+$/, '') || 'Untitled';
      if (projectNameInput) projectNameInput.value = projectState.name;
      markSaved();
      window.EditorView.fit();
      if (window.__setEditorEmpty) window.__setEditorEmpty(false);
      window.OIGHideEmptyState?.();
    } catch (error) {
      toast(`Could not open image: ${error.message}`, 'error');
    } finally {
      if (els.fileInput) els.fileInput.value = '';
    }
  });

  // ---- Empty state lifecycle ----
  // The empty state is a create surface shown until the user engages the doc.
  document.getElementById('view')?.addEventListener('pointerdown', () => {
    if (window.__setEditorEmpty) window.__setEditorEmpty(false);
  });

  // ---- React to editor events ----
  let booting = true;
  editor.on('change', () => {
    renderLayers();
    window.EditorView.draw();
    if (!booting) markDirty();
  });
  editor.on('selection', () => renderLayers());
  editor.on('history', () => renderHistory());

  // ---- Boot ----
  window.EditorView.bind(editor);
  // Start on a transparent document so the "Create" launcher can show through.
  try {
    editor.init(1024, 1024, 'transparent');
  } catch (error) {
    toast(`Editor failed to initialise: ${error.message}`, 'error', 9000);
  }
  window.EditorView.fit();
  // Wire the AI generation panel (model dropdown, Generate button, progress,
  // capability guards). Without this the Create pane has an empty model list
  // and a dead Generate button. bind() internally loads the model options.
  window.EditorAI?.bind(editor);
  // Ensure the create surface is visible on first load.
  if (window.__setEditorEmpty) window.__setEditorEmpty(true);

  // ---- Projects modal wiring ----
  const projectsModal = document.getElementById('projectsModal');
  projectsModal?.querySelectorAll('[data-close]').forEach(btn => {
    btn.addEventListener('click', () => { projectsModal.hidden = true; });
  });
  projectsModal?.addEventListener('click', (e) => { if (e.target === projectsModal) projectsModal.hidden = true; });
  document.getElementById('projectsNew')?.addEventListener('click', () => {
    if (projectsModal) projectsModal.hidden = true;
    openNew();
  });

  // Ctrl+S / Ctrl+O / Ctrl+Shift+S
  document.addEventListener('keydown', (e) => {
    if (!(e.ctrlKey || e.metaKey)) return;
    if (e.key === 's' && e.shiftKey) { e.preventDefault(); exportPng(); return; }
    if (e.key === 's') { e.preventDefault(); saveProject(false); return; }
    if (e.key === 'o') { e.preventDefault(); openProjectsModal(); return; }
  });

  // Boot finished — future changes are real edits to persist.
  setTimeout(() => { booting = false; }, 0);

  // Dismiss the create launcher as soon as the user begins drawing on the canvas.
  const view = document.getElementById('view');
  view?.addEventListener('pointerdown', () => window.OIGHideEmptyState?.(), { once: true });
  window.__oigHideEmptyState = () => window.OIGHideEmptyState?.();
})();
