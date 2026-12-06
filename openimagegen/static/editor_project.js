
'use strict';

// OpenImageGen Editor — project persistence (IndexedDB) + document serialization.
//
// The editor document is a list of Layer objects, each owning a <canvas>. To
// persist a project we serialize every layer canvas to a PNG data URL plus its
// metadata (name, opacity, blend, visibility, locked). The AI mask is stored as
// a single transparent PNG overlay. History snapshots stay in-memory only; this
// module serializes the *current* document state.
//
// IndexedDB database: "oig-editor"
//   store "projects" (keyPath "id") — { id, name, width, height, layers[], mask, createdAt, updatedAt }

(() => {
  const DB_NAME = 'oig-editor';
  const DB_VERSION = 1;
  const STORE = 'projects';

  let dbPromise = null;

  function openDb() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      if (!('indexedDB' in window)) {
        reject(new Error('IndexedDB is not available in this browser.'));
        return;
      }
      const request = indexedDB.open(DB_NAME, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(STORE)) {
          const store = db.createObjectStore(STORE, { keyPath: 'id' });
          store.createIndex('updatedAt', 'updatedAt');
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error('Could not open project database.'));
    });
    return dbPromise;
  }

  function tx(db, mode) {
    return db.transaction(STORE, mode).objectStore(STORE);
  }

  function requestToPromise(request) {
    return new Promise((resolve, reject) => {
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  // Convert a layer canvas to a data URL. Uses PNG to keep alpha.
  function layerToDataUrl(canvas) {
    return canvas.toDataURL('image/png');
  }

  // Bound the number of history snapshots persisted per project so the
  // serialized footprint stays a predictable window rather than growing
  // without limit over a long editing session.
  const MAX_PERSISTED_HISTORY = 15;

  // Convert one timeline snapshot into a persistable record: every layer's
  // backing canvas becomes a PNG data URL alongside its metadata.
  function serializeSnapshot(snapshot) {
    const layers = (snapshot.layers || []).map(layer => ({
      id: layer.id,
      name: layer.name,
      visible: layer.visible !== false,
      opacity: typeof layer.opacity === 'number' ? layer.opacity : 1,
      blend: layer.blend || 'source-over',
      locked: Boolean(layer.locked),
      dataUrl: layerToDataUrl(layer.data),
    }));
    return {
      label: snapshot.label || 'edit',
      width: snapshot.width,
      height: snapshot.height,
      activeId: snapshot.activeId,
      layers,
    };
  }

  // Persist a bounded window of the editor history timeline so undo/redo
  // survives a reload. Keeps the most recent snapshots and, wherever possible,
  // the current cursor state.
  function serializeHistory(editor) {
    const timeline = editor.timeline || [];
    if (!timeline.length) return null;
    let start = Math.max(0, timeline.length - MAX_PERSISTED_HISTORY);
    if (editor.cursor >= 0 && editor.cursor < start) start = editor.cursor;
    const window = timeline.slice(start);
    return {
      entries: window.map(serializeSnapshot),
      cursor: Math.max(0, editor.cursor - start),
    };
  }

  // Rebuild one timeline entry from its persisted record. Layer data URLs are
  // decoded back into canvases that the editor's `_restore` method accepts.
  async function deserializeSnapshot(stored) {
    const width = stored.width;
    const height = stored.height;
    const layers = [];
    for (const layerStored of stored.layers || []) {
      const canvas = await dataUrlToCanvas(layerStored.dataUrl, width, height);
      layers.push({
        id: layerStored.id,
        name: layerStored.name || 'Layer',
        visible: layerStored.visible !== false,
        opacity: typeof layerStored.opacity === 'number' ? layerStored.opacity : 1,
        blend: layerStored.blend || 'source-over',
        locked: Boolean(layerStored.locked),
        data: canvas,
      });
    }
    return {
      label: stored.label || 'edit',
      width,
      height,
      activeId: stored.activeId,
      layers,
    };
  }

  // Serialize the current editor state into a persistable project payload.
  function serializeProject(editor, name = 'Untitled') {
    const layers = editor.layers.map(layer => ({
      id: layer.id,
      name: layer.name,
      visible: layer.visible,
      opacity: layer.opacity,
      blend: layer.blend,
      locked: layer.locked,
      dataUrl: layerToDataUrl(layer.canvas),
    }));
    const maskDataUrl = editor.maskCanvas ? layerToDataUrl(editor.maskCanvas) : null;
    return {
      name: name.trim() || 'Untitled',
      width: editor.width,
      height: editor.height,
      layers,
      mask: maskDataUrl,
      activeId: editor.activeId,
      // Persist a bounded window of the history so users can still undo/redo
      // after closing and reopening the project.
      history: serializeHistory(editor),
    };
  }

  // Rebuild a canvas from a data URL. Returns a promise resolving to a canvas.
  function dataUrlToCanvas(dataUrl, width, height) {
    return new Promise((resolve, reject) => {
      if (!dataUrl) {
        const empty = window.makeCanvas(width, height);
        resolve(empty);
        return;
      }
      const img = new Image();
      img.onload = () => {
        const canvas = window.makeCanvas(width, height);
        canvas.getContext('2d').drawImage(img, 0, 0);
        resolve(canvas);
      };
      img.onerror = () => reject(new Error('Could not decode a stored layer image.'));
      img.src = dataUrl;
    });
  }

  // Rehydrate a persisted project into the live editor instance.
  async function applyProject(editor, project) {
    const width = project.width;
    const height = project.height;
    editor.width = width;
    editor.height = height;
    editor.layers = [];
    editor.maskCanvas = window.makeCanvas(width, height);
    editor.selection = null;

    for (const stored of project.layers || []) {
      const canvas = await dataUrlToCanvas(stored.dataUrl, width, height);
      const layer = new window.Layer({ name: stored.name, width, height });
      layer.id = stored.id;
      layer.visible = stored.visible !== false;
      layer.opacity = typeof stored.opacity === 'number' ? stored.opacity : 1;
      layer.blend = stored.blend || 'source-over';
      layer.locked = Boolean(stored.locked);
      layer.ctx.drawImage(canvas, 0, 0);
      layer.invalidate();
      editor.layers.push(layer);
    }
    if (!editor.layers.length) {
      editor.layers.push(new window.Layer({ name: 'Background', width, height }));
    }
    if (project.mask) {
      try {
        const maskCanvas = await dataUrlToCanvas(project.mask, width, height);
        editor.maskCanvas.getContext('2d').drawImage(maskCanvas, 0, 0);
      } catch (error) {
        console.warn('Could not restore mask:', error);
      }
    }
    editor.activeId = project.activeId && editor.layers.some(l => l.id === project.activeId)
      ? project.activeId
      : editor.layers[editor.layers.length - 1].id;
    // Restore the persisted history window. If the project was saved before
    // history persistence existed, fall back to a single base state.
    if (project.history && Array.isArray(project.history.entries) && project.history.entries.length) {
      editor.timeline = await Promise.all(project.history.entries.map(deserializeSnapshot));
      const requested = Number(project.history.cursor);
      editor.cursor = Number.isFinite(requested) && requested >= 0 && requested < editor.timeline.length
        ? requested
        : editor.timeline.length - 1;
    } else {
      editor.timeline = [];
      editor.cursor = -1;
      editor._pushTimeline(`Open “${project.name || 'project'}”`);
      editor.cursor = editor.timeline.length - 1;
    }
    editor.emit('history');
    editor.emit('change');
    editor.emit('selection');
  }

  const ProjectStore = {
    async list() {
      const db = await openDb();
      const store = tx(db, 'readonly');
      const all = await requestToPromise(store.getAll());
      return (all || []).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    },

    async get(id) {
      const db = await openDb();
      return requestToPromise(tx(db, 'readonly').get(id));
    },

    async save(id, payload) {
      const db = await openDb();
      const now = Date.now();
      const record = {
        ...payload,
        id: id || `proj_${now}_${Math.random().toString(36).slice(2, 8)}`,
        createdAt: payload.createdAt || now,
        updatedAt: now,
      };
      await requestToPromise(tx(db, 'readwrite').put(record));
      return record;
    },

    async remove(id) {
      const db = await openDb();
      await requestToPromise(tx(db, 'readwrite').delete(id));
    },

    serialize: serializeProject,
    apply: applyProject,
  };

  window.ProjectStore = ProjectStore;
})();
