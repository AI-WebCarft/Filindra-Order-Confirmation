import { I18n, t } from "./i18n.js";
import { createOrb } from "./orb.js";
import { Sound } from "./sound.js";

/* ====================================================================== INTERFACE */
export function startUI(engine) {
  const $ = (id) => document.getElementById(id);
  const icon = (name, cls = "") => `<svg class="i ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* stockage refusé */ } } };
  const reducedMq = matchMedia("(prefers-reduced-motion: reduce)"), darkMq = matchMedia("(prefers-color-scheme: dark)");
  const calm = () => reducedMq.matches;

  const FIELDS = ["request", "order", "status", "delivery", "client"];
  const MODELS = { scratch: ["m.scratch.name", "wave"], pretrained: ["m.pretrained.name", "layers"] };
  const GLIDE = 800;
  /* état unique de l'interface ; state.model est l'une des deux configurations données par /api/status */
  const state = { model: "scratch", server: null, typing: false, detail: null, loading: false, phase: "idle", voice: "idle", theme: store.get("va-theme"), fields: {}, identity: "none", mic: "off", banner: null, seconds: 0, outcome: null, history: [], callLang: "fr" };
  const app = $("app"), orbEl = $("orb");
  if (I18n.LANGS[store.get("va-lang")]) I18n.lang = store.get("va-lang");
  let token = 0, clock = 0;

  /* ---------- carte « Demande en cours » */
  const rows = {};
  for (const f of FIELDS) {
    const row = document.createElement("div"); row.className = "row";
    row.innerHTML = `<dt></dt><dd><span class="sk"></span><span class="v"></span><span class="tag" hidden></span>${icon("check", "m")}</dd>`;
    $("rows").append(row); rows[f] = row;
  }
  /* code postal : en entier seulement le temps de le relire, puis masqué (identité vérifiée ou bloquée, appel terminé) */
  const settled = (type) => state.identity === "verified" || (type === "postal" && (state.identity === "locked" || state.phase === "end"));
  const mask = (type, v) => (!settled(type) ? v : type === "order" ? "••" + v.slice(-2) : type === "postal" ? v.slice(0, 2) + "•••" : v);
  function fieldText(f) {
    const v = state.fields[f]?.value;
    if (v == null) return "";
    if (f === "order") return t("v.order", { id: `\u2066${mask("order", v.id)}\u2069` }) + (v.products?.length ? ` · ${v.products.join(", ")}` : "");
    return f === "client" ? v : t("v." + v);
  }
  function renderCard() {
    for (const f of FIELDS) {
      const row = rows[f], text = fieldText(f), confirm = state.fields[f]?.status === "confirm";
      row.firstChild.textContent = t("f." + f);
      row.classList.toggle("set", !!text);
      const [, v, tag, check] = row.lastChild.children;
      if (text) v.textContent = text;
      tag.hidden = !confirm; tag.textContent = t("toConfirm"); check.toggleAttribute("hidden", confirm);
      row.lastChild.setAttribute("aria-label", text || t("v.empty"));
    }
    $("identity").dataset.state = state.identity; $("identity-text").textContent = t("id." + state.identity);
    $("empty").classList.toggle("on", state.phase === "idle");
    const done = state.phase === "end" && state.outcome !== "none";
    $("done").classList.toggle("on", done); $("request").classList.toggle("finished", done);
  }
  function flash(el) { el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }

  /* valeur sans pastille dans la phrase (nom, statut, livraison) : le mot qui la dit, sinon le dernier mot de la phrase */
  function spokenWord(value) {
    const key = (s) => s.toLowerCase().normalize("NFD").replace(/[^\p{L}\d ]/gu, ""), wanted = key(value).split(" ").filter((w) => w.length > 2);
    const said = [...document.querySelectorAll(".msg:last-child .w")];
    return said.findLast((w) => wanted.includes(key(w.textContent))) ?? said.at(-1);
  }
  /* lien animé entre le mot reconnu et le champ qu'il remplit */
  function link(source, to, value) {
    const all = document.querySelectorAll(`.msg:last-child [data-entity="${source}"]`), from = all[all.length - 1] ?? (value && spokenWord(value));
    if (!from) return;
    if (from.classList.contains("chip")) from.classList.add("lit");
    if (calm()) return;
    setTimeout(() => {
      if (!from.isConnected) return;
      const a = from.getBoundingClientRect(), b = to.getBoundingClientRect(), side = b.right < a.left, after = b.left > a.right;
      const x1 = side ? a.left - 2 : after ? a.right + 2 : a.left + a.width / 2, y1 = side || after ? a.top + a.height / 2 : a.top - 2;
      const x2 = side ? b.right + 4 : after ? b.left - 4 : b.left + b.width / 2, y2 = side || after ? b.top + b.height / 2 : b.bottom + 2;
      const m = (x1 + x2) / 2, n = (y1 + y2) / 2;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", side || after ? `M${x1} ${y1}C${m} ${y1} ${m} ${y2} ${x2} ${y2}` : `M${x1} ${y1}C${x1} ${n} ${x2} ${n} ${x2} ${y2}`);
      path.setAttribute("pathLength", 1); $("links").append(path);
      path.animate([{ strokeDasharray: "0 1", strokeDashoffset: 0 }, { strokeDasharray: "1 1", strokeDashoffset: 0, offset: .55 }, { strokeDasharray: "1 1", strokeDashoffset: -1 }], { duration: 950, easing: "cubic-bezier(.5,0,.3,1)", fill: "both" }).finished.then(() => path.remove(), () => path.remove());
    }, 120);
  }

  /* ---------- transcription */
  const view = $("transcript"), lines = $("lines"), AGES = [["0px", 1], ["1px", .62], ["2.2px", .38], ["3.6px", .22], ["5px", .1]];
  const open = new Map(), chips = [];          // chips : pastilles affichées et leur valeur complète
  let scroll = 0, speed = 0, goal = 0, fadeMax = 84, lastWord = null;
  function message(id, who) {
    let m = open.get(id);
    if (m) return m;
    const el = document.createElement("article"); el.className = `msg ${who}`; el.lang = I18n.tag(state.callLang); el.dir = I18n.dir(state.callLang);
    const h = document.createElement("h3"), p = document.createElement("p"); h.textContent = t(who, {}, state.callLang);
    el.append(h, p); lines.append(el);
    m = { el, p, who, parts: [] }; open.set(id, m); state.history.push(m);
    const all = [...lines.children];
    all.forEach((x, i) => { const [b, o] = AGES[Math.min(all.length - 1 - i, AGES.length - 1)]; x.style.setProperty("--b", b); x.style.setProperty("--o", o); });
    return m;
  }
  function addWord(m, { pre = "", text, entity, tail = "" }) {
    const w = document.createElement("span"); w.className = "w";
    const shown = mask(entity, text), chip = entity && entity !== "intent";
    if (chip) { const c = document.createElement("span"); c.className = "chip"; c.dataset.entity = entity; c.textContent = shown; chips.push([c, text]); if (entity !== "name") c.dir = "ltr"; w.append(pre, c, tail); }
    else { w.textContent = pre + text + tail; if (entity) w.dataset.entity = entity; if (/^[€\d]/.test(text)) w.dir = "ltr"; }
    if (m.parts.length) m.p.append(" ");
    m.p.append(w); m.parts.push({ pre, text, entity, tail });
    follow(w); void w.offsetWidth; w.classList.add("on");
  }
  const plain = (m) => m.parts.map((x) => x.pre + mask(x.entity, x.text) + x.tail).join(" ");
  const lineText = (m) => `${t(m.who, {}, state.callLang)} : ${plain(m)}`;
  function finish(id, who, interrupted) {
    const m = open.get(id); if (!m) return;
    open.delete(id);
    if (interrupted) { const c = document.createElement("span"); c.className = "cut"; c.textContent = `— ${t("cut", {}, state.callLang)}`; m.p.append(c); m.cut = true; follow(c); }
    const line = document.createElement("p"); line.lang = m.el.lang; m.line = line; line.textContent = lineText(m); $("log").append(line);
  }
  function maskTranscript() {
    for (const [chip, raw] of chips) chip.textContent = mask(chip.dataset.entity, raw);
    for (const m of state.history) if (m.line) m.line.textContent = lineText(m);
  }
  /* défilement : ressort amorti vers la ligne du dernier mot, image par image */
  function follow(w) {
    lastWord = w;
    goal = w ? Math.max(0, w.getBoundingClientRect().bottom - lines.getBoundingClientRect().top + 20 - view.clientHeight) : 0;
    if (!w || calm()) { scroll = goal; speed = 0; place(); }
  }
  function place() { lines.style.transform = `translateY(${-scroll.toFixed(2)}px)`; view.style.setProperty("--fade", `${Math.min(fadeMax, scroll * 2).toFixed(1)}px`); }
  function stepScroll(dt) {
    if (Math.abs(goal - scroll) < .05 && Math.abs(speed) < .5) return;
    speed += (42 * (goal - scroll) - 13 * speed) * dt; scroll += speed * dt; place();
  }

  /* ---------- rendus dépendant de la langue ou de l'état */
  const euros = (cents) => new Intl.NumberFormat(I18n.lang === "en" ? "en" : "fr", { style: "currency", currency: "EUR" }).format(cents / 100);
  const clockText = () => `${Math.floor(state.seconds / 60)}:${String(state.seconds % 60).padStart(2, "0")}`;
  function renderLive() { $("live-text").textContent = t("live", { t: clockText() }); }
  function renderVoice() {
    const box = $("state"), old = box.querySelector("span:not(.out)"), key = state.phase === "call" && state.voice !== "idle" ? state.voice : null;
    const silent = key === "listening" && (state.mic !== "on" || state.typing);      // rien n'écoute : on le dit
    const id = key + silent + I18n.lang; if (old?.dataset.k === id) return;
    if (old) { old.classList.add("out"); setTimeout(() => old.remove(), 170); }
    if (!key) return;
    const s = document.createElement("span"); s.dataset.k = id; s.textContent = t(silent ? "s.write" : "s." + key);
    if (key === "speaking") { const h = document.createElement("small"); h.textContent = ` · ${t("s.hint")}`; s.append(h); }
    box.append(s);
  }
  function renderControls() {
    const dark = isDark(), label = (el, text) => { el.setAttribute("aria-label", text); el.title = text; };
    $("theme").innerHTML = icon(dark ? "sun" : "moon"); label($("theme"), t(dark ? "theme.light" : "theme.dark"));
    $("sound").innerHTML = icon(Sound.enabled ? "sound" : "nosound"); label($("sound"), t(Sound.enabled ? "sound.off" : "sound.on")); $("sound").setAttribute("aria-pressed", Sound.enabled);
    $("mic").innerHTML = icon(state.mic === "on" ? "mic" : "nomic"); label($("mic"), t(state.mic === "on" ? "mic.mute" : state.mic === "wait" ? "mic.wait" : "mic.on")); $("mic").setAttribute("aria-busy", state.mic === "wait"); $("mic").setAttribute("aria-pressed", state.mic === "on");
    label(orbEl, t("interrupt"));
    const name = t(MODELS[state.model][0]), ic = MODELS[state.model][1];
    $("model-btn").innerHTML = `${icon(ic)}<span>${name}</span>${state.loading ? `<span class="state" role="status">${t("loading")}</span>` : ""}${icon("chev", "chev")}`;
    $("model-btn").setAttribute("aria-label", `${t("model")} : ${name}${state.loading ? ", " + t("loading") : ""}`);
    $("lang-btn").textContent = I18n.LANGS[I18n.lang][1]; $("lang-btn").setAttribute("aria-label", `${t("lang")} : ${I18n.LANGS[I18n.lang][0]}`);
    $("begin").disabled = state.loading; $("begin").textContent = t(state.loading ? "preparing" : "begin");
    $("copy").textContent = t("copy");
  }
  function renderBanner() {
    const b = state.banner; $("banner").classList.toggle("on", !!b); $("banner").inert = !b;
    if (b) { $("banner-text").textContent = t(b === "retrying" ? "e.retrying" : "e." + b); $("banner-act").hidden = b === "retrying"; if (b !== "retrying") $("banner-act").textContent = t(`e.${b}.act`); }
  }
  function renderSummary() { if (state.outcome) { $("summary-title").textContent = t("sum." + state.outcome); const o = state.detail; $("summary-text").textContent = t("sum.text", { t: clockText() }) + (o?.products ? ` · ${o.products.join(", ")}, ${euros(o.total_cents)}` : ""); } }
  function renderAll() {
    const r = document.documentElement; r.lang = I18n.tag(); r.dir = I18n.dir(); document.title = t("title");
    for (const el of document.querySelectorAll("[data-t]")) el.textContent = t(el.dataset.t);
    for (const el of document.querySelectorAll("[data-t-label]")) { const s = t(el.dataset.tLabel); el.setAttribute("aria-label", s); if (el.tagName === "BUTTON") el.title = s; }
    for (const el of document.querySelectorAll("[data-t-hint]")) el.placeholder = t(el.dataset.tHint);
    renderControls(); renderCard(); renderLive(); renderVoice(); renderBanner(); renderSummary(); modelMenu.render(); langMenu.render();
  }
  const isDark = () => (state.theme ? state.theme === "dark" : darkMq.matches);
  function applyTheme() {
    if (state.theme) document.documentElement.dataset.theme = state.theme; else delete document.documentElement.dataset.theme;
    orb.setDark(isDark()); renderControls();
  }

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
    const render = () => { menu.innerHTML = items().map(([id, html, attrs = ""]) => `<button class="opt" type="button" role="menuitemradio" tabindex="-1" data-id="${id}" aria-checked="${id === current()}" ${attrs}>${html}${icon("check", "tick")}</button>`).join(""); };
    return { render };
  }
  const modelMenu = createMenu($("model-btn"), $("model-menu"), {
    items: () => Object.entries(MODELS).map(([id, [name, ic]]) => [id, `${icon(ic)}<span><b>${t(name)}</b><small>${modelText(id)}</small></span><span class="badge">${t(modelState(id))}</span>`]),
    current: () => state.model, pick: setModel,
  });
  const langMenu = createMenu($("lang-btn"), $("lang-menu"), {
    items: () => Object.entries(I18n.LANGS).map(([id, [name, , tag]]) => [id, `<span>${name}</span>`, `lang="${tag}"`]),
    current: () => I18n.lang, pick: (id) => { I18n.lang = id; store.set("va-lang", id); renderAll(); requestAnimationFrame(resized); },
  });
  /* modèles réellement utilisés par ce choix, et s'ils tiennent dans la mémoire libre en ce moment */
  const preset = (id) => { const p = state.server?.configurations[id]; return p && { stt: p.stt, nlu: p.nlu, tts: p.tts }; };
  const modelText = (id) => { const p = preset(id); return p ? `${p.stt} · ${p.nlu} · ${p.tts}` : t("m." + id); };
  function modelState(id) {
    const p = preset(id); if (!p) return "m.unknown";
    const loaded = state.server.loaded.map((x) => x.name);
    return loaded.includes(p.stt) || state.server.configurations[id].required_gb <= state.server.ram_free_gb ? "ready" : "m.ram";
  }
  async function refreshModels() { try { state.server = await engine.status(); } catch { state.server = null; } if (!$("model-menu").classList.contains("open")) modelMenu.render(); else for (const o of $("model-menu").children) { o.querySelector("small").textContent = modelText(o.dataset.id); o.querySelector(".badge").textContent = t(modelState(o.dataset.id)); } }
  $("model-btn").addEventListener("click", refreshModels);
  let loads = 0;
  async function setModel(id) {
    if (id === state.model) return;
    const n = ++loads;
    state.model = id; state.loading = true; modelMenu.render(); renderControls();
    await engine.setModel(id);
    if (n === loads) { state.loading = false; renderControls(); }
  }

  /* ---------- orbe et boucle d'animation unique */
  const orb = createOrb(orbEl, calm);
  let raf = 0, last = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, .05); last = now;
    orb.step(dt, engine.level);                                              // volume réel : voix de la personne ou de l'assistante
    stepScroll(dt);
    raf = requestAnimationFrame(frame);
  }
  function loop() {                                                          // arrêtée si l'onglet est masqué ou le mouvement réduit
    cancelAnimationFrame(raf);
    if (calm()) { orb.setState(orb.state); follow(lastWord); } else if (!document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); }
  }
  function resized() {
    const box = orbEl.offsetParent; if (!box) return;
    document.documentElement.style.setProperty("--dy", `${box.clientHeight / 2 - (orbEl.offsetTop + orbEl.offsetHeight / 2)}px`);
    fadeMax = Math.min(84, view.clientHeight * .2);
    if (calm()) orb.redraw();
    if (lastWord) follow(lastWord);
  }

  /* ---------- déroulé de l'appel */
  function setPhase(p) {
    state.phase = p; app.dataset.phase = p; orbEl.disabled = p !== "call";
    $("dock").inert = p !== "call"; $("summary").inert = p !== "end"; $("begin-box").inert = p !== "idle";
    renderCard(); renderVoice();
  }
  function setVoice(s) { state.voice = s; orb.setState(s === "loading" ? "thinking" : s); renderVoice(); }
  function setBanner(b) { state.banner = b; renderBanner(); }
  function keyboard(on) {
    $("keys-fold").classList.toggle("on", on); $("keys-fold").inert = !on; $("keys-btn").setAttribute("aria-pressed", on); state.typing = on; engine.setManual(on); renderVoice();
    if (on) $("keys-input").focus({ preventScroll: true });
  }
  async function startCall() {
    if (state.phase !== "idle" || state.loading) return;
    const id = ++token;
    state.callLang = "fr"; state.seconds = 0; state.detail = null;             // les modèles ne parlent que français
    state.outcome = null; renderLive(); setPhase("call"); Sound.play("start");
    clearInterval(clock); clock = setInterval(() => { if (!document.hidden && state.banner !== "connection") { state.seconds++; renderLive(); } }, 1000);
    $("hang").focus({ preventScroll: true });
    await wait(calm() ? 0 : GLIDE + 40); if (id !== token) return;
    app.classList.add("talking"); setVoice("loading");
    const first = toggleMic(), models = refreshModels();                        // l'autorisation est demandée avant que l'assistante parle
    await Promise.all([first, models]); if (id !== token) return;
    engine.start({ voice: state.mic === "on", model: state.model });
  }
  function closeLine() { clearInterval(clock); engine.stop(); state.mic = "off"; setBanner(null); keyboard(false); renderControls(); }
  function endCall(outcome, order) {                                                // fin normale : le résultat reste affiché
    const focused = $("dock").contains(document.activeElement) || document.activeElement === orbEl;
    closeLine(); state.outcome = outcome; state.detail = order; setVoice("idle"); setPhase("end"); maskTranscript(); renderSummary(); Sound.play("end");
    if (focused) $("again").focus({ preventScroll: true });
  }
  async function reset() {                                                   // raccrocher ou nouvel appel : retour au centre
    const id = ++token;
    closeLine(); if (state.phase === "call") Sound.play("end");
    state.fields = {}; state.identity = "none"; state.outcome = null;
    app.classList.remove("talking"); setVoice("idle"); setPhase("idle");
    setTimeout(() => { if (state.phase === "idle" && !$("privacy").open) $("begin").focus({ preventScroll: true }); }, calm() ? 30 : 620);
    await wait(calm() ? 0 : 400); if (id !== token) return;
    lines.replaceChildren(); $("log").replaceChildren(); open.clear(); chips.length = 0; state.history = []; follow(null);
  }
  function interrupt() { if (state.voice === "speaking") { engine.interrupt(); Sound.play("cut"); } }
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
    const text = state.history.map((m) => `${t(m.who, {}, state.callLang)} : ${plain(m)}${m.cut ? ` — ${t("cut", {}, state.callLang)}` : ""}`).join("\n");
    let ok = true;
    try { await navigator.clipboard.writeText(text); } catch {
      const a = document.createElement("textarea"); a.value = text; a.style.cssText = "position:fixed;opacity:0"; document.body.append(a); a.select(); ok = document.execCommand("copy"); a.remove(); $("copy").focus();
    }
    $("copy").textContent = t(ok ? "copied" : "copyFail"); setTimeout(() => { $("copy").textContent = t("copy"); }, 1800);
  }

  /* ---------- événements du moteur : le seul lien entre moteur et interface */
  engine.on.onUserSpeech = (e) => speech(e, "client");
  engine.on.onAssistantReply = (e) => speech(e, "agent");
  function speech({ id, delta, final, interrupted }, who) {
    if (delta) addWord(message(id, who), delta);
    if (final) finish(id, who, interrupted);
  }
  engine.on.onFieldUpdate = ({ field, value, status, source, fresh }) => {
    if (field === "identity") {
      state.identity = value === "review" ? "pending" : value; renderCard();          // relecture : la vérification est en cours
      if (status === "set") { maskTranscript(); Sound.play("cut"); } else if (value === "locked") maskTranscript();
      if (source) link(source, $("identity"));
      return;
    }
    state.fields[field] = { value, status }; renderCard(); if (!fresh) return;
    flash(rows[field]); link(source, rows[field], fieldText(field));
  };
  engine.on.onStateChange = ({ state: s, outcome, order }) => (s === "ended" ? endCall(outcome, order) : setVoice(s));
  engine.on.onHelp = (kind) => { if (kind === "pause" && state.phase === "call" && state.mic === "on") toggleMic(); };   // l'assistante vient d'annoncer la pause
  engine.on.onError = ({ code }) => {
    if (state.phase !== "call") return;
    if (code === "mic") { state.mic = "off"; renderControls(); } else if (code !== "voice") setVoice("idle");
    setBanner(code); renderVoice();
  };

  /* ---------- commandes */
  $("begin").addEventListener("click", startCall);
  $("hang").addEventListener("click", reset);
  $("again").addEventListener("click", reset);
  orbEl.addEventListener("click", interrupt);
  $("mic").addEventListener("click", toggleMic);
  $("keys-btn").addEventListener("click", () => keyboard($("keys-btn").getAttribute("aria-pressed") !== "true"));
  $("keys").addEventListener("submit", (e) => { e.preventDefault(); if (engine.sendText($("keys-input").value)) { $("keys-input").value = ""; if (state.banner) setBanner(null); } });
  $("banner-act").addEventListener("click", async () => {
    if (state.banner === "mic") { setBanner(null); return keyboard(true); }
    if (state.banner === "voice") return setBanner(null);
    if (state.banner === "session") return reset();
    const id = token; setBanner("retrying"); await engine.retry(); if (id === token && state.banner === "retrying") setBanner(null);
  });
  $("copy").addEventListener("click", copyTranscript);
  $("sound").addEventListener("click", () => { Sound.toggle(); renderControls(); });
  $("theme").addEventListener("click", () => { state.theme = isDark() ? "light" : "dark"; store.set("va-theme", state.theme); applyTheme(); });
  $("privacy-open").addEventListener("click", () => $("privacy").showModal());
  $("privacy-close").addEventListener("click", () => $("privacy").close());
  $("privacy").addEventListener("click", (e) => { if (e.target === $("privacy")) $("privacy").close(); });
  document.addEventListener("visibilitychange", loop);
  reducedMq.addEventListener("change", loop);
  darkMq.addEventListener("change", applyTheme);

  /* ---------- départ : l'orbe est posé au centre sans animation */
  applyTheme(); renderAll(); keyboard(false); setPhase("idle");
  orbEl.style.transition = "none"; resized(); void orbEl.offsetWidth; orbEl.style.transition = "";
  const ro = new ResizeObserver(resized); ro.observe($("main")); ro.observe(view);
  document.fonts?.ready.then(resized);
  loop(); refreshModels();
  addEventListener("pagehide", () => engine.stop());                           // onglet fermé : l'appel est raccroché
}
