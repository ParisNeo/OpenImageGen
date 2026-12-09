
/**
 * @file        auth.js
 * @author      ParisNeo
 * @description Self-contained login / first-run bootstrap / registration overlay.
 *
 * Auto-injected into every UI page by the server (see app.py `_serve_html`).
 *
 * Behaviour on load (GET /v1/auth/me):
 *  - `bootstrap_required`  -> "Create Administrator" form (POST /v1/auth/bootstrap)
 *  - not signed in + auth   -> "Sign in" form, plus a "Register" tab when the
 *                              admin's registration mode allows self-service.
 *  - provides window.oigAuth.me() / .logout() / .refresh() helpers.
 *
 * The session cookie is HttpOnly and set by the server; this script only drives
 * the forms and reads the resolved identity. Registration can return
 * `pending` (approval mode) or `created` (open mode -> cookie set, reload).
 */
(function () {
  "use strict";
  if (window.oigAuth && window.oigAuth.__installed) return;

  const STYLE_ID = "oig-auth-style";
  const OVERLAY_ID = "oig-auth-overlay";

  function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
      #${OVERLAY_ID}{position:fixed;inset:0;z-index:100000;display:flex;
        align-items:center;justify-content:center;background:rgba(8,10,16,.82);
        backdrop-filter:blur(6px);font-family:system-ui,Segoe UI,Roboto,sans-serif;}
      #${OVERLAY_ID} .oig-card{width:min(390px,92vw);background:#161a24;color:#e7ebf3;
        border:1px solid #2a3244;border-radius:14px;padding:26px 24px;
        box-shadow:0 24px 64px rgba(0,0,0,.55);}
      #${OVERLAY_ID} h2{margin:0 0 4px;font-size:19px;font-weight:650;}
      #${OVERLAY_ID} p.sub{margin:0 0 16px;font-size:13px;color:#93a0b8;}
      #${OVERLAY_ID} .tabs{display:flex;gap:6px;margin-bottom:16px;}
      #${OVERLAY_ID} .tab{flex:1;text-align:center;padding:8px;border-radius:8px;
        font-size:13px;font-weight:600;cursor:pointer;background:#0e1219;color:#93a0b8;
        border:1px solid #2a3244;}
      #${OVERLAY_ID} .tab.active{background:#4a7bff;color:#fff;border-color:#4a7bff;}
      #${OVERLAY_ID} label{display:block;font-size:12px;color:#aab4c8;margin:12px 0 5px;}
      #${OVERLAY_ID} input{width:100%;box-sizing:border-box;padding:10px 11px;
        background:#0e1219;color:#e7ebf3;border:1px solid #2a3244;border-radius:9px;
        font-size:14px;outline:none;}
      #${OVERLAY_ID} input:focus{border-color:#5b8cff;}
      #${OVERLAY_ID} button.oig-submit{margin-top:18px;width:100%;padding:11px;border:0;
        border-radius:9px;background:#4a7bff;color:#fff;font-size:14px;font-weight:600;
        cursor:pointer;}
      #${OVERLAY_ID} button.oig-submit:hover{background:#3d6aee;}
      #${OVERLAY_ID} button.oig-submit:disabled{opacity:.55;cursor:default;}
      #${OVERLAY_ID} .err{color:#ff7a7a;font-size:12.5px;margin-top:12px;min-height:16px;}
      #${OVERLAY_ID} .ok{color:#5bd18b;font-size:13px;margin-top:12px;line-height:1.5;}
    `;
    document.head.appendChild(style);
  }

  function closeOverlay() {
    const el = document.getElementById(OVERLAY_ID);
    if (el) el.remove();
  }

  async function api(path, body) {
    const res = await fetch(path, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await res.json(); } catch (e) { /* ignore */ }
    return { ok: res.ok, status: res.status, data };
  }

  // buildCard renders a single form. `tabs`, when supplied, is an array of
  // {key,label,render} entries shown as a pill switcher above the form.
  function buildCard({ title, subtitle, fields, submitLabel, onSubmit, withUserField, tabs, activeTab }) {
    injectStyles();
    closeOverlay();
    const overlay = document.createElement("div");
    overlay.id = OVERLAY_ID;
    const card = document.createElement("div");
    card.className = "oig-card";

    const h2 = document.createElement("h2");
    h2.textContent = title;
    const sub = document.createElement("p");
    sub.className = "sub";
    sub.textContent = subtitle;
    card.appendChild(h2);
    card.appendChild(sub);

    if (tabs && tabs.length > 1) {
      const bar = document.createElement("div");
      bar.className = "tabs";
      tabs.forEach((t) => {
        const el = document.createElement("div");
        el.className = "tab" + (t.key === activeTab ? " active" : "");
        el.textContent = t.label;
        el.addEventListener("click", () => t.onSelect());
        bar.appendChild(el);
      });
      card.appendChild(bar);
    }

    const inputs = {};
    if (withUserField) {
      const lbl = document.createElement("label");
      lbl.textContent = "Username";
      const inp = document.createElement("input");
      inp.type = "text";
      inp.value = "admin";
      inp.autocomplete = "username";
      card.appendChild(lbl);
      card.appendChild(inp);
      inputs.user = inp;
    }
    fields.forEach((f) => {
      const lbl = document.createElement("label");
      lbl.textContent = f.label;
      const inp = document.createElement("input");
      inp.type = f.type || "password";
      inp.autocomplete = f.autocomplete || "current-password";
      card.appendChild(lbl);
      card.appendChild(inp);
      inputs[f.key] = inp;
    });

    const msg = document.createElement("div");
    msg.className = "err";
    card.appendChild(msg);

    const btn = document.createElement("button");
    btn.className = "oig-submit";
    btn.textContent = submitLabel;
    card.appendChild(btn);

    async function submit() {
      btn.disabled = true;
      msg.className = "err";
      msg.textContent = "";
      try {
        const payload = {};
        if (withUserField) payload.user_id = (inputs.user.value || "").trim();
        fields.forEach((f) => { payload[f.key] = inputs[f.key].value; });
        const result = await onSubmit(payload);
        if (result && result.notice) {
          msg.className = "ok";
          msg.textContent = result.notice;
        } else if (result && !result.ok) {
          msg.textContent = (result.data && result.data.detail) || "Request failed.";
        }
      } catch (e) {
        msg.textContent = "Network error. Please try again.";
      } finally {
        btn.disabled = false;
      }
    }
    btn.addEventListener("click", submit);
    card.addEventListener("keydown", (ev) => { if (ev.key === "Enter") submit(); });

    overlay.appendChild(card);
    document.body.appendChild(overlay);
    const first = withUserField ? inputs.user : (fields[0] && inputs[fields[0].key]);
    if (first) setTimeout(() => first.focus(), 30);
  }

  function showBootstrap() {
    buildCard({
      title: "Create Administrator",
      subtitle: "First run: set a password for the default admin account.",
      withUserField: true,
      fields: [{ key: "password", label: "Password (min 8 characters)" }],
      submitLabel: "Create admin & sign in",
      onSubmit: async (payload) => {
        const result = await api("/v1/auth/bootstrap", payload);
        if (result.ok) window.location.reload();
        return result;
      },
    });
  }

  function showLogin(me) {
    const allowRegister = me && me.allow_registration;
    const tabs = allowRegister ? [
      { key: "login", label: "Sign in", onSelect: () => showLogin(me) },
      { key: "register", label: "Register", onSelect: () => showRegister(me) },
    ] : null;
    buildCard({
      title: "Sign in",
      subtitle: "Enter your credentials to access your workspace.",
      withUserField: true,
      tabs,
      activeTab: "login",
      fields: [{ key: "password", label: "Password" }],
      submitLabel: "Sign in",
      onSubmit: async (payload) => {
        const result = await api("/v1/auth/login", payload);
        if (result.ok) window.location.reload();
        return result;
      },
    });
  }

  function showRegister(me) {
    const approval = me && me.registration_mode === "approval";
    const tabs = [
      { key: "login", label: "Sign in", onSelect: () => showLogin(me) },
      { key: "register", label: "Register", onSelect: () => showRegister(me) },
    ];
    buildCard({
      title: "Create account",
      subtitle: approval
        ? "Your request will be sent to an administrator for approval."
        : "Choose a username and password to get started.",
      withUserField: true,
      tabs,
      activeTab: "register",
      fields: [{ key: "password", label: "Password (min 8 characters)" }],
      submitLabel: approval ? "Request account" : "Create account",
      onSubmit: async (payload) => {
        const result = await api("/v1/auth/register", payload);
        if (!result.ok) return result;
        if (result.data && result.data.status === "created") {
          window.location.reload();
          return result;
        }
        return {
          ok: true,
          notice: "Account request submitted. An administrator will review it soon.",
        };
      },
    });
  }

  const oigAuth = {
    __installed: true,
    _me: null,
    async me() {
      try {
        const res = await fetch("/v1/auth/me", { credentials: "same-origin" });
        this._me = await res.json();
      } catch (e) {
        this._me = null;
      }
      return this._me;
    },
    async logout() {
      await api("/v1/auth/logout", {});
      window.location.reload();
    },
    refresh() { return this.me(); },
  };
  window.oigAuth = oigAuth;

  document.addEventListener("DOMContentLoaded", async () => {
    const me = await oigAuth.me();
    if (!me) return;
    if (me.bootstrap_required) {
      showBootstrap();
    } else if (me.auth_enabled && me.user_id === "anonymous") {
      showLogin(me);
    }
  });
})();
