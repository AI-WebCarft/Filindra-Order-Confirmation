import { I18n, t } from "./i18n.js";
import { createOrb } from "./orb.js";

/* ====================================================================== INTERFACE */
export function startUI(engine) {
  const $ = (id) => document.getElementById(id);
  const icon = (name, cls = "") => `<svg class="i ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* stockage refusé */ } } };
  const reducedMq = matchMedia("(prefers-reduced-motion: reduce)"), calm = () => reducedMq.matches;

  const FACTS = ["request", "order", "status", "delivery", "client", "identity"], MODELS = ["scratch", "pretrained"];
  /* état unique de l'interface */
  const state = { model: "scratch", chosen: false, server: null, detail: null, loading: false, phase: "idle", voice: "idle", theme: store.get("va-theme") === "dark" ? "dark" : "light", facts: {}, identity: "none", mic: "off", banner: null, seconds: 0, outcome: null, history: [] };
  const app = $("app"), orbEl = $("orb"), view = $("transcript"), keys = $("keys");
  if (I18n.LANGS[store.get("va-lang")]) I18n.lang = store.get("va-lang");
  let token = 0, clock = 0, loads = 0;

  /* ---------- ce que l'assistante a compris : seulement les informations connues */
  const mask = (type, v) => (state.identity !== "verified" ? v : type === "order" ? "••" + v.slice(-2) : type === "postal" ? v.slice(0, 2) + "•••" : v);
  function factText(f) {
    if (f === "identity") return state.identity === "none" ? "" : t("id." + state.identity);
    const v = state.facts[f]?.value;
    if (v == null) return "";
    if (f === "order") return t("v.order", { id: `\u2066${mask("order", v.id)}\u2069` }) + (v.products?.length ? ` · ${v.products.join(", ")}` : "");
    return f === "client" ? v : t("v." + v);
  }
  function renderFacts() {
    $("facts").replaceChildren(...FACTS.filter(factText).map((f) => {
      const box = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
      const confirm = state.facts[f]?.status === "confirm" || (f === "identity" && state.identity !== "verified");
      box.className = confirm ? "wait" : f === "identity" ? "good" : "";
      dt.textContent = t("f." + f); dd.textContent = factText(f) + (confirm && f !== "identity" ? ` (${t("toConfirm")})` : "");
      box.append(dt, dd); return box;
    }));
  }

  /* ---------- transcription */
  const open = new Map();
  const shown = (x) => x.pre + mask(x.entity, x.text) + x.tail;
  const plain = (m) => m.parts.map(shown).join(" ");
  const lineText = (m) => `${t(m.who)} : ${plain(m)}${m.cut ? ` (${t("cut")})` : ""}`;
  function speech({ id, delta, final, interrupted }, who) {
    let m = open.get(id);
    if (!m && delta) {
      const el = document.createElement("article"), h = document.createElement("h3"), p = document.createElement("p");
      el.className = `msg ${who}`; h.textContent = t(who); p.lang = "fr"; p.dir = "ltr";                 // la conversation est en français
      el.append(h, p); view.append(el);
      m = { p, h, who, parts: [], words: [] }; open.set(id, m); state.history.push(m);
    }
    if (!m) return;
    const atEnd = view.scrollHeight - view.scrollTop - view.clientHeight < 90;
    if (delta) {
      const part = { ...delta, pre: delta.pre ?? "", tail: delta.tail ?? "" }, w = document.createElement("span");
      w.className = "w"; w.textContent = shown(part);
      if (m.parts.length) m.p.append(" ");
      m.p.append(w); m.parts.push(part); m.words.push(w);
    }
    if (final) {
      open.delete(id); m.cut = !!interrupted;
      if (interrupted) { const c = document.createElement("span"); c.className = "cut"; c.textContent = ` (${t("cut")})`; m.p.append(c); }
      $("spoken").textContent = lineText(m);
    }
    if (atEnd) view.scrollTop = view.scrollHeight;                                       // ne dérange pas qui relit plus haut
  }
  function maskTranscript() { for (const m of state.history) m.words.forEach((w, i) => { w.textContent = shown(m.parts[i]); }); }

  /* ---------- rendus dépendant de la langue ou de l'état */
  const euros = (cents) => new Intl.NumberFormat(I18n.lang === "en" ? "en" : "fr", { style: "currency", currency: "EUR" }).format(cents / 100);
  const label = (el, text) => { el.setAttribute("aria-label", text); el.title = text; };
  function renderVoice() {
    const deaf = state.voice === "listening" && state.mic !== "on";                       // rien n'écoute : on le dit
    const text = state.phase !== "call" || state.voice === "idle" ? "" : t(deaf ? (state.mic === "muted" ? "s.paused" : "s.write") : "s." + state.voice) + (state.voice === "speaking" ? ` · ${t("s.hint")}` : "");
    if ($("state").textContent !== text) $("state").textContent = text;
  }
  function renderControls() {
    const dark = state.theme === "dark", on = state.mic === "on";
    $("theme").innerHTML = icon(dark ? "sun" : "moon"); label($("theme"), t(dark ? "theme.light" : "theme.dark"));
    $("mic").innerHTML = icon(on ? "mic" : "nomic"); label($("mic"), t(on ? "mic.mute" : state.mic === "wait" ? "mic.wait" : "mic.on")); $("mic").setAttribute("aria-busy", state.mic === "wait"); $("mic").setAttribute("aria-pressed", on);
    label(orbEl, t("interrupt"));
    const name = t(`m.${state.model}.name`);
    $("model-btn").innerHTML = `<span>${name}</span>${icon("chev", "chev")}`; $("model-btn").setAttribute("aria-label", `${t("model")} : ${name}`);
    $("lang-btn").textContent = I18n.LANGS[I18n.lang][1]; $("lang-btn").setAttribute("aria-label", `${t("lang")} : ${I18n.LANGS[I18n.lang][0]}`);
    $("begin").disabled = state.loading; $("begin").textContent = t(state.loading ? "preparing" : "begin"); $("copy").textContent = t("copy");
  }
  function renderBanner() {
    const b = state.banner; $("banner").hidden = !b; if (!b) return;
    $("banner-text").textContent = t("e." + b); $("banner-act").hidden = b === "retrying";
    if (b !== "retrying") $("banner-act").textContent = t(`e.${b}.act`);
  }
  function renderSummary() {
    if (!state.outcome) return;
    const o = state.detail; $("summary-title").textContent = t("sum." + state.outcome);
    $("summary-text").textContent = t("sum.text", { t: `${Math.floor(state.seconds / 60)}:${String(state.seconds % 60).padStart(2, "0")}` }) + (o?.products ? ` · ${o.products.join(", ")}, ${euros(o.total_cents)}` : "");
  }
  /* l'assistante répond à toute heure ; les conseillers ont des horaires. Sans serveur, on ne promet rien. */
  function renderHours() {
    const s = state.server, a = $("assistant-open"), h = $("advisors-open");
    a.dataset.open = s ? "yes" : "no"; a.textContent = t(s ? "open.assistant" : "open.down");
    h.dataset.open = s?.advisors_open ? "yes" : "no"; h.textContent = t("open.advisors") + (s ? ` · ${t(s.advisors_open ? "open.now" : "open.closed")}` : "");
    $("privacy-kept").textContent = t(s?.log_days ? "privacy.kept" : "privacy.keptAlways", { d: s?.log_days });
  }
  function renderAll() {
    const r = document.documentElement; r.lang = I18n.tag(); r.dir = I18n.dir(); document.title = t("title");
    for (const el of document.querySelectorAll("[data-t]")) el.textContent = t(el.dataset.t);
    for (const el of document.querySelectorAll("[data-t-label]")) { const s = t(el.dataset.tLabel); el.setAttribute("aria-label", s); if (el.tagName === "BUTTON") el.title = s; }
    for (const el of document.querySelectorAll("[data-t-hint]")) el.placeholder = t(el.dataset.tHint);
    for (const m of state.history) m.h.textContent = t(m.who);
    renderControls(); renderFacts(); renderVoice(); renderBanner(); renderSummary(); renderHours(); modelMenu.render(); langMenu.render();
  }
  function applyTheme() { document.documentElement.dataset.theme = state.theme; orb.setDark(state.theme === "dark"); renderControls(); }

  /* ---------- menus accessibles */
  function createMenu(btn, menu, { items, current, pick }) {
    const isOpen = () => menu.classList.contains("open");
    function toggle(v, refocus) {
      menu.classList.toggle("open", v); btn.setAttribute("aria-expanded", v);
      if (v) (menu.querySelector('[aria-checked="true"]') ?? menu.firstChild).focus({ preventScroll: true }); else if (refocus) btn.focus({ preventScroll: true });
    }
    btn.addEventListener("click", () => toggle(!isOpen(), true));
    btn.addEventListener("keydown", (e) => { if (e.key === "ArrowDown" && !isOpen()) { e.preventDefault(); toggle(true); } });
    menu.addEventListener("click", (e) => { const o = e.target.closest(".opt"); if (o) { toggle(false, true); pick(o.dataset.id); } });
    menu.addEventListener("keydown", (e) => {
      const opts = [...menu.children], i = opts.indexOf(document.activeElement), n = opts.length;
      const to = { ArrowDown: (i + 1) % n, ArrowUp: (i - 1 + n) % n, Home: 0, End: n - 1 }[e.key];
      if (to !== undefined) { e.preventDefault(); opts[to].focus(); } else if (e.key === "Escape") { e.stopPropagation(); toggle(false, true); } else if (e.key === "Tab") toggle(false);
    });
    document.addEventListener("pointerdown", (e) => { if (isOpen() && !menu.contains(e.target) && !btn.contains(e.target)) toggle(false); });
    return { render() { menu.innerHTML = items().map(([id, html, attrs = ""]) => `<button class="opt" type="button" role="menuitemradio" tabindex="-1" data-id="${id}" aria-checked="${id === current()}" ${attrs}>${html}${icon("check", "tick")}</button>`).join(""); } };
  }
  const modelMenu = createMenu($("model-btn"), $("model-menu"), {
    items: () => MODELS.map((id) => [id, `<span><b>${t(`m.${id}.name`)}</b><small>${t("m." + id)}${fits(id) ? "" : ` · ${t("m.ram")}`}</small></span>`]),
    current: () => state.model, pick: setModel,
  });
  const langMenu = createMenu($("lang-btn"), $("lang-menu"), {
    items: () => Object.entries(I18n.LANGS).map(([id, [name, , tag]]) => [id, `<span>${name}</span>`, `lang="${tag}"`]),
    current: () => I18n.lang, pick: (id) => { I18n.lang = id; store.set("va-lang", id); renderAll(); },
  });
  function fits(id) {                                                        // tient dans la mémoire libre en ce moment ?
    const c = state.server?.configurations[id];
    return !c || state.server.loaded.some((x) => x.name === c.stt) || c.required_gb <= state.server.ram_free_gb;
  }
  async function refresh() {
    try { state.server = await engine.status(); } catch { state.server = null; }
    renderHours(); if (!$("model-menu").classList.contains("open")) modelMenu.render();
  }
  async function setModel(id) {
    if (id === state.model) return;
    const n = ++loads; state.model = id; state.chosen = true; state.loading = true; modelMenu.render(); renderControls();
    await engine.setModel(id);
    if (n === loads) { state.loading = false; renderControls(); }
  }

  /* ---------- orbe et boucle d'animation unique, arrêtée si l'onglet est masqué ou le mouvement réduit */
  const orb = createOrb(orbEl, calm);
  let raf = 0, last = 0;
  function frame(now) { orb.step(Math.min((now - last) / 1000, .05), engine.level); last = now; raf = requestAnimationFrame(frame); }
  function loop() {
    cancelAnimationFrame(raf);
    if (calm()) orb.setState(orb.state); else if (!document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); }
  }

  /* ---------- déroulé de l'appel */
  function setPhase(p) { state.phase = p; app.dataset.phase = p; orbEl.disabled = p !== "call"; renderFacts(); renderVoice(); }
  function setVoice(s) { state.voice = s; orb.setState(s === "loading" ? "thinking" : s); renderVoice(); }
  function setBanner(b) { state.banner = b; renderBanner(); }
  async function startCall() {
    if (state.phase !== "idle" || state.loading) return;
    const id = ++token;
    Object.assign(state, { seconds: 0, detail: null, outcome: null, facts: {}, identity: "none", history: [] });
    view.replaceChildren(); $("spoken").textContent = ""; open.clear(); keys.value = ""; engine.setManual(false);
    setPhase("call"); setVoice("loading"); $("mic").focus({ preventScroll: true });
    clearInterval(clock); clock = setInterval(() => { if (state.banner !== "connection") state.seconds++; }, 1000);
    await toggleMic(); if (id !== token) return;                              // autorisation demandée avant que l'assistante parle
    engine.start({ voice: state.mic === "on", model: state.model }); refresh();
  }
  function closeLine() { clearInterval(clock); engine.stop(); state.mic = "off"; setBanner(null); renderControls(); }
  function endCall(outcome, order) {                                          // fin normale : le résultat reste affiché
    const focused = $("dock").contains(document.activeElement) || document.activeElement === orbEl;
    closeLine(); state.outcome = outcome; state.detail = order; setVoice("idle"); setPhase("end"); renderSummary();
    if (focused) $("again").focus({ preventScroll: true });
  }
  function reset() { ++token; closeLine(); setVoice("idle"); setPhase("idle"); refresh(); $("begin").focus({ preventScroll: true }); }
  async function toggleMic() {
    if (state.mic === "on" || state.mic === "muted") { state.mic = state.mic === "on" ? "muted" : "on"; engine.muteMic(state.mic === "muted"); renderVoice(); return renderControls(); }
    if (state.mic === "wait") return;                                         // autorisation ou ouverture en cours
    const id = token; state.mic = "wait"; renderControls();
    try {
      await engine.openMic();
      if (id !== token || state.phase !== "call") { if (state.phase !== "call") engine.stop(); return; }
      state.mic = "on"; if (state.banner === "mic") setBanner(null);
    } catch { if (id === token) { state.mic = "off"; if (state.phase === "call" && !state.banner) setBanner("mic"); } }
    renderVoice(); renderControls();
  }
  async function copyTranscript() {
    const text = state.history.map(lineText).join("\n");
    let ok = true;
    try { await navigator.clipboard.writeText(text); } catch { ok = false; }
    $("copy").textContent = t(ok ? "copied" : "copyFail"); setTimeout(() => { $("copy").textContent = t("copy"); }, 1800);
  }

  /* ---------- événements du moteur : le seul lien entre moteur et interface */
  engine.on.onUserSpeech = (e) => speech(e, "client");
  engine.on.onAssistantReply = (e) => speech(e, "agent");
  engine.on.onFieldUpdate = ({ field, value, status }) => {
    if (field === "identity") { state.identity = value; maskTranscript(); } else state.facts[field] = { value, status };
    renderFacts();
  };
  engine.on.onStateChange = ({ state: s, outcome, order }) => (s === "ended" ? endCall(outcome, order) : setVoice(s));
  /* difficultés répétées : le clavier est proposé ; puis le micro se met en pause au lieu de tourner en rond */
  engine.on.onHelp = (help) => {
    if (help === "pause" && state.mic === "on") toggleMic();
    if (!state.banner || state.banner === "keyboard") setBanner(help);
    keys.focus({ preventScroll: true });
  };
  engine.on.onError = ({ code }) => {
    if (state.phase !== "call") return;
    if (code === "mic") { state.mic = "off"; renderControls(); } else if (code !== "voice") setVoice("idle");
    setBanner(code); renderVoice();
  };

  /* ---------- commandes */
  $("begin").addEventListener("click", startCall);
  $("hang").addEventListener("click", reset);
  $("again").addEventListener("click", () => { reset(); startCall(); });
  orbEl.addEventListener("click", () => engine.interrupt());
  $("mic").addEventListener("click", () => { if (state.banner === "pause") setBanner(null); toggleMic(); });
  keys.addEventListener("input", () => engine.setManual(!!keys.value.trim()));                    // on écrit : le bruit des touches n'est pas écouté
  $("dock").addEventListener("submit", (e) => {
    e.preventDefault();
    if (!engine.sendText(keys.value)) return;
    keys.value = ""; engine.setManual(false); if (state.banner) setBanner(null);
  });
  $("banner-act").addEventListener("click", async () => {
    const b = state.banner;
    if (b === "mic" || b === "keyboard") { setBanner(null); return keys.focus(); }
    if (b === "pause") { setBanner(null); return state.mic === "on" ? undefined : toggleMic(); }
    if (b === "voice") return setBanner(null);
    if (b === "session") return reset();
    const id = token; setBanner("retrying"); await engine.retry(); if (id === token && state.banner === "retrying") setBanner(null);
  });
  $("copy").addEventListener("click", copyTranscript);
  $("theme").addEventListener("click", () => { state.theme = state.theme === "dark" ? "light" : "dark"; store.set("va-theme", state.theme); applyTheme(); });
  $("privacy-open").addEventListener("click", () => $("privacy").showModal());
  $("privacy-close").addEventListener("click", () => $("privacy").close());
  document.addEventListener("visibilitychange", loop);
  reducedMq.addEventListener("change", loop);
  addEventListener("resize", () => { if (calm()) orb.redraw(); });
  addEventListener("pagehide", () => engine.stop());                           // onglet fermé : l'appel est raccroché

  applyTheme(); renderAll(); setPhase("idle"); loop();
  refresh().then(() => { if (!state.chosen && state.phase === "idle" && state.server) { state.model = state.server.default; renderControls(); modelMenu.render(); } });
  setInterval(() => { if (state.phase === "idle" && !document.hidden) refresh(); }, 60000);
}
