/* ======================================================================
   MOTEUR : le seul lien entre l'interface et le serveur local. Il enchaîne micro → serveur → voix → micro.

   Méthodes    start({ voice, model })  stop()  interrupt()  sendText(texte) -> accepté ?
               openMic()  muteMic(bool)  setManual(bool)  retry()  setModel(nom)  status()  level
   Événements  onUserSpeech     { id, delta: { text, entity, tail } } puis { id, final: true }
               onAssistantReply idem, plus { id, final: true, interrupted: true }
               onFieldUpdate    { field, value, status: "set" | "confirm" | "pending", source }
               onStateChange    { state: loading|listening|thinking|speaking|interrupted|ended, outcome, order }
               onHelp           "keyboard" | "pause" : le client n'arrive pas à se faire comprendre
               onError          { code: connection|memory|audio|model|internal|session|voice|mic }

   Tout vient du serveur : aucune réponse, aucune donnée n'est inventée ici.
   ====================================================================== */
const PATIENCE = 900, PATIENCE_NUMBERS = 1400;      // on dicte un numéro avec des pauses
const SILENCE = 12000;                              // personne ne parle : l'assistante relance le client
const OUTCOMES = { annuler: "cancelled", confirmer: "confirmed", modifier_adresse: "modified", modifier_creneau: "modified", modifier_quantite: "modified" };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function createEngine({ mic, player, request = (...a) => fetch(...a), silence = SILENCE }) {
  const on = { onUserSpeech() {}, onAssistantReply() {}, onFieldUpdate() {}, onStateChange() {}, onHelp() {}, onError() {} };
  let run = 0, ids = 0, session = null, options = {}, known = 0, card = {};
  let streaming = null;          // tour en cours de réception
  let speech = null;             // réponse en cours de lecture
  let last = null;               // dernière demande, gardée en mémoire jusqu'à sa réponse
  let presented = false;         // la dernière réponse a été jouée (ou affichée) jusqu'au bout
  let question = null, manual = false, phase = "idle", quiet = 0;

  const set = (state, more = {}) => { phase = state; on.onStateChange({ state, ...more }); };
  const fail = (code) => { clearTimeout(quiet); mic.pause(); phase = "failed"; on.onError({ code }); };

  /* ---------- écoute */
  function listen() {
    if (phase === "ended" || phase === "failed") return;
    set("listening");
    if (!manual) mic.listen(question === "identity" || question === "info" ? PATIENCE_NUMBERS : PATIENCE);
    waitForSpeech();
  }
  /* Relance après un silence : jamais si le micro est fermé ou coupé, ni pendant que le client parle ou écrit. */
  function waitForSpeech() {
    clearTimeout(quiet);
    if (manual || !mic.ready || mic.muted) return;
    quiet = setTimeout(() => { if (phase === "listening") ask({ path: "silence" }); }, silence);
  }
  mic.onStart = () => clearTimeout(quiet);
  mic.onNoise = () => { if (phase === "listening") waitForSpeech(); };
  /* Pendant la voix, seule une parole franche compte : elle coupe la voix et la suite de la réponse (barge-in). */
  mic.onSpeech = () => { if (voiceHeard()) bargeIn(); };
  mic.onUtterance = (data) => {
    if (voiceHeard()) return;                    // son court pendant la voix (écho, « hm ») : jamais envoyé
    ask({ path: `audio?heard=${presented}`, type: "audio/wav", body: data });
  };
  const voiceHeard = () => !!speech?.hearing && !speech.cut;
  /* le micro écoute pendant que l'assistante parle, derrière la porte anti-écho */
  function hearDuring(me) {
    if (me.hearing || manual || !mic.ready || mic.muted || last?.bye) return;
    me.hearing = true;
    mic.listen(PATIENCE, 150, () => player.rms ?? 0);
  }
  function hush() { if (session) request(`/api/sessions/${session}/cancel`, { method: "POST" }).catch(() => {}); }
  function bargeIn() {
    const me = speech; me.stop(); me.hearing = false; set("interrupted"); hush();
    /* le micro continue la même phrase : elle partira à la fin, comme d'habitude */
  }
  mic.onLost = () => { if (session) on.onError({ code: "mic" }); };

  /* ---------- texte affiché */
  function words(text, spoken) {
    const spelled = new Set();                                 // code postal relu chiffre par chiffre : écrit normalement et masquable
    const joined = text.replace(/\b\d( \d){4}\b/g, (m) => { const code = m.replaceAll(" ", ""); spelled.add(code); return code; });
    return joined.split(/\s+/).filter(Boolean).map((word) => {
      const [, pre, core, tail] = word.match(/^([«"(]*)(.*?)([.,;:!?»")]*)$/);
      const entity = core === card.order?.id || (spoken && /^\d{4}$/.test(core)) ? "order" : spelled.has(core) || (spoken && /^\d{5}$/.test(core)) ? "postal"
        : spoken && /^(annul|confirm|modifi|chang)/i.test(core) ? "intent" : undefined;
      return { pre, text: core, entity, tail };
    });
  }
  function showUser(text) {
    const id = `u${++ids}`;
    for (const delta of words(text, true)) on.onUserSpeech({ id, delta });
    on.onUserSpeech({ id, final: true });
  }

  /* ---------- carte : seulement ce qui a changé */
  function showCard(next) {
    if (!next) return;
    const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null), old = card;
    const diff = Object.fromEntries(["request", "order", "status", "delivery", "client", "client_status", "identity"].map((k) => [k, !same(next[k], old[k])]));
    /* `fresh` : la valeur elle-même est nouvelle, donc animée ; « à confirmer » qui disparaît ne l'est pas */
    const put = (field, value, status, source, before = old[field]) => on.onFieldUpdate({ field, value, status, source, fresh: value != null && !same(value, before) });
    card = next;
    if (diff.request) put("request", next.request?.action, next.request?.status, "intent", old.request?.action);
    if (diff.order) put("order", next.order, "set", "order");
    for (const k of ["status", "delivery"]) if (diff[k]) put(k, next[k], "set", k);
    if (diff.client || diff.client_status) put("client", next.client, next.client_status ?? "set", "client");
    if (diff.identity) put("identity", next.identity, next.identity === "verified" ? "set" : "pending", "postal");
  }

  /* ---------- voix : phrase après phrase, le texte suit la lecture */
  function createSpeech() {
    const me = { id: `a${++ids}`, text: "", said: "", cut: false, queued: 0, chain: Promise.resolve(), timers: [], shown: 0 };
    const show = (list) => { for (const delta of list) { me.shown++; on.onAssistantReply({ id: me.id, delta }); } };
    me.add = ({ url, text = "" }) => {
      const id = run, sound = request(url).then((r) => { if (!r.ok) throw new Error("audio"); return r.arrayBuffer(); }).then(player.load);
      sound.catch(() => {});                                    // traité à la lecture
      me.queued++;
      me.chain = me.chain.then(async () => {
        const rest = words(text);
        let buffer = null;
        try { buffer = me.cut ? null : await sound; } catch { me.silent = true; }
        if (id !== run || me.cut) return;
        if (buffer) {
          set("speaking"); hearDuring(me);
          const size = rest.reduce((n, w) => n + w.text.length + 2, 0); let at = 0;
          for (const w of [...rest]) { me.timers.push(setTimeout(() => show([rest.shift()]), at / size * buffer.duration * 1000)); at += w.text.length + 2; }
          await player.play(buffer);
          me.timers.forEach(clearTimeout); me.timers = [];
        }
        if (id !== run || me.cut) return;
        show(rest.splice(0)); me.said += ` ${text}`; me.queued--;
        if (!me.queued && !me.complete) set("thinking");       // la phrase suivante est encore en préparation
      });
    };
    me.end = async () => {                                      // toutes les phrases sont reçues
      me.complete = true; await me.chain;
      if (me.cut) return;
      const flat = (s) => s.replace(/\s+/g, " ").trim(), all = flat(me.text), said = flat(me.said);
      const missing = all.startsWith(said) ? all.slice(said.length) : said ? "" : all;
      show(words(missing));                                     // voix indisponible : le texte reste complet
      if (me.shown) on.onAssistantReply({ id: me.id, final: true });
    };
    me.stop = () => {
      me.cut = true; me.timers.forEach(clearTimeout); player.stop();
      if (me.shown) on.onAssistantReply({ id: me.id, final: true, interrupted: true });
    };
    return me;
  }

  /* ---------- un tour : lecture des étapes au fil de l'eau */
  async function* steps(response) {
    const reader = response.body.getReader(), decoder = new TextDecoder(); let rest = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      const lines = (rest + decoder.decode(value, { stream: true })).split("\n"); rest = lines.pop();
      for (const line of lines) if (line) yield JSON.parse(line);
    }
  }
  async function post(path, type, body) {
    for (let i = 0; ; i++) {
      const r = await request(path, { method: "POST", headers: { "content-type": type }, body });
      if (r.status !== 409 || i === 20) return r;
      await sleep(400);                                        // le serveur termine le tour précédent
    }
  }
  async function receive(events, id, me) {
    let view = null, error = null;
    for await (const e of events) {
      if (id !== run) return null;
      if (e.type === "session") session = e.id;
      else if (e.type === "stage") { if (!me.cut && phase !== "speaking") set(e.loading ? "loading" : "thinking"); }
      else if (e.type === "transcript") { if (e.text && !e.rejected && !last?.shown) { if (last) last.shown = true; showUser(e.text); } }
      else if (e.type === "card") showCard(e.card);
      else if (e.type === "reply") me.text = e.text;
      else if (e.type === "audio") me.add(e);
      else if (e.type === "done") view = e.view;
      else if (e.type === "error") error = e.code;
    }
    if (id !== run) return null;
    if (!view) { me.stop(); throw Object.assign(new Error(error ?? "connection"), { code: error ?? "connection" }); }
    return view;
  }
  async function turn(open) {
    const id = run, me = speech = createSpeech();
    presented = false; set("thinking");
    let settle; streaming = new Promise((r) => { settle = r; });
    try {
      const view = await receive(await open(), id, me);
      if (!view) return;
      known = view.history.length; question = view.question; last = null; showCard(view.card); settle();
      const bye = view.decision?.type === "au_revoir";
      if (bye) last = { bye };
      await me.end();
      if (id !== run) return;
      if (bye) { set("ended", { outcome: OUTCOMES[view.card.executed.at(-1)] ?? "none", order: view.card.order }); return; }
      if (view.reply && !view.audio_urls.length) on.onError({ code: "voice" });
      if (me.cut) return;                                      // déjà en écoute
      me.hearing = false; presented = true; listen();
      if (view.help) on.onHelp(view.help);
    } catch (e) {
      if (id !== run) return;
      if (!e.code) console.warn(e);
      if (e.code === "audio") last = null;                     // son refusé : le renvoyer ne servirait à rien
      fail(e.code ?? "connection");
    } finally { settle(); }
  }
  async function open(path, type, body) {
    const r = await post(path, type, body);
    if (r.ok) return steps(r);
    const { code } = await r.json().catch(() => ({}));
    throw Object.assign(new Error(code), { code: ["session", "audio", "model"].includes(code) ? code : "connection" });
  }
  const begin = () => turn(() => open("/api/sessions", "application/json", JSON.stringify({ voice: !!options.voice, model: options.model })));
  async function ask(demand) {
    const id = run;
    clearTimeout(quiet); mic.pause(); last = demand; set("thinking");
    await streaming;                                           // réponse interrompue : le serveur finit d'abord
    if (id !== run || phase === "ended") return;
    last = demand;
    if (demand.text && !demand.shown) { demand.shown = true; showUser(demand.text); }
    return turn(() => open(`/api/sessions/${session}/${demand.path}`, demand.type, demand.body));
  }

  /* Après une coupure, le serveur a peut-être déjà traité la demande : on ne l'envoie JAMAIS deux fois. */
  async function* replay(view) {
    if (last && !last.shown && view.transcript) yield { type: "transcript", text: view.transcript };
    yield { type: "card", card: view.card }; yield { type: "reply", text: view.reply };
    for (const url of view.audio_urls) yield { type: "audio", url };
    yield { type: "done", view };
  }
  async function retry() {
    const id = run;
    if (!session) { begin(); return; }
    for (;;) {
      let r;
      try { r = await request(`/api/sessions/${session}`); } catch { if (id === run) fail("connection"); return; }
      if (id !== run) return;
      if (r.status === 404) return fail("session");
      if (!r.ok) return fail("connection");
      const { busy, view } = await r.json();
      if (busy) { await sleep(700); if (id !== run) return; continue; }
      if (view && view.history.length > known) { turn(async () => replay(view)); return; }
      if (last?.path) { ask(last); return; }
      phase = "idle"; listen(); return;
    }
  }

  return {
    on, retry,
    start(o = {}) { run++; session = null; last = null; known = 0; card = {}; question = null; options = o; phase = "idle"; streaming = null; begin(); },
    stop() {
      run++; phase = "idle"; clearTimeout(quiet); mic.pause(); mic.close(); if (speech) { speech.cut = true; speech.timers.forEach(clearTimeout); } player.stop(); speech = last = null;
      if (session) request(`/api/sessions/${session}`, { method: "DELETE", keepalive: true }).catch(() => {});
      session = null;
    },
    /* arrête seulement la voix : une action déjà exécutée le reste */
    interrupt() {
      if (phase !== "speaking" || !speech) return;
      const id = run, bye = last?.bye; speech.stop(); speech.hearing = false; set("interrupted"); hush();
      if (!bye) setTimeout(() => { if (id === run && phase === "interrupted") listen(); }, 450);
    },
    sendText(text) {
      const clean = text.trim(), speaking = phase === "speaking" && !last?.bye;
      if (!clean || !(phase === "listening" || phase === "interrupted" || speaking || (phase === "failed" && session))) return false;
      if (speaking) { speech.stop(); speech.hearing = false; hush(); on.onStateChange({ state: "interrupted" }); }
      ask({ path: "text", type: "application/json", body: JSON.stringify({ text: clean, heard: presented }), text: clean });
      return true;
    },
    openMic: () => mic.open().then(() => { if (phase === "listening") listen(); }),
    muteMic(v) { mic.muted = v; if (phase === "listening") waitForSpeech(); },
    /* clavier ouvert : le bruit des touches ne doit pas partir comme une phrase */
    setManual(v) { if (manual === v) return; manual = v; if (v) { clearTimeout(quiet); mic.pause(); } else if (phase === "listening") listen(); },
    async setModel(model) {
      options = { ...options, model };
      if (session) await request(`/api/sessions/${session}/models`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ model }) }).catch(() => {});
    },
    async status() { const r = await request("/api/status"); if (!r.ok) throw new Error("status"); return r.json(); },
    get level() { return phase === "speaking" ? player.level : phase === "listening" ? mic.level : 0; },
  };
}
