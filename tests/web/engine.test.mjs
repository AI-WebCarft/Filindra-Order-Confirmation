/* Moteur : enchaînement écoute → serveur → voix. Le micro, la lecture et le serveur sont faux UNIQUEMENT ici. */
import { after, test } from "node:test";
import assert from "node:assert/strict";
import { createEngine } from "../../app/web/js/engine.js";

const engines = []; after(() => engines.forEach((e) => e.stop()));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(check, what) { for (let i = 0; i < 400; i++) { if (check()) return; await sleep(5); } assert.fail(`jamais : ${what}`); }
const CARD = { request: null, order: null, status: null, delivery: null, client: null, identity: "none", executed: [] };

function setup({ clip = 40, silence } = {}) {
  const log = [], calls = [], answers = [], errors = [], server = { history: 1, view: null, busy: false };
  const mic = { ready: true, listening: false, listens: [], gated: [], muted: false, level: 0, async open() {}, close() {}, pause() { mic.listening = false; mic.gate = null; },
    listen(p, d, voice) { mic.listening = true; mic.gate = voice; (voice ? mic.gated : mic.listens).push(p); } };
  let stop = null;
  const player = { level: 0, played: [], async load(b) { return { duration: clip / 1000, b }; },
    play(b) { player.played.push(b); return new Promise((r) => { const t = setTimeout(() => r(true), clip); stop = () => { clearTimeout(t); r(false); }; }); }, stop() { stop?.(); } };
  const view = (o) => ({ history: Array(server.history), question: "else", decision: {}, audio_urls: ["/x"], card: CARD, transcript: "", reply: "", ...o });
  const reply = (text, o = {}, before = []) => { server.history += 2; const v = view({ reply: text, ...o }); server.view = v; return { before, text, v, audio: o.audio ?? text.split(/(?<=[.?!]) /), wait: o.wait ?? 0 }; };
  async function request(path, init = {}) {
    calls.push([init.method ?? "GET", path, init.body]);
    if (path.startsWith("/wav")) return new Response(new ArrayBuffer(8));
    if (init.method === "DELETE") return new Response(null, { status: 204 });
    if (path.endsWith("/cancel")) return Response.json({ was_speaking: true });
    if (!init.method) return Response.json({ busy: server.busy, view: server.view });
    if (init.method === "PUT") return Response.json({});
    const a = answers.shift();
    if (a instanceof Error) throw a;
    if (a.status) return Response.json({ code: a.code }, { status: a.status });
    const enc = new TextEncoder();
    return new Response(new ReadableStream({ async start(c) {
      const send = (e) => c.enqueue(enc.encode(JSON.stringify(e) + "\n"));
      send({ type: "session", id: "s1" }); for (const e of a.before) send(e);
      if (a.error) { send({ type: "error", code: a.error }); return c.close(); }
      send({ type: "card", card: a.v.card }); send({ type: "reply", text: a.text });
      for (const [i, s] of a.audio.entries()) { if (i) await sleep(a.wait); send({ type: "audio", url: `/wav/${i}`, text: s }); }
      if (a.lost) return c.close();
      await sleep(a.wait); send({ type: "done", view: { ...a.v, audio_urls: a.audio.map((_, i) => `/wav/${i}`) } }); c.close();
    } }));
  }
  const engine = createEngine({ mic, player, request, silence }), said = { client: [], agent: [] }; engines.push(engine);
  engine.on.onStateChange = (e) => { if (log.at(-1) !== e.state) log.push(e.state); if (e.state === "ended") log.end = e; };
  const line = (who) => ({ id, delta, interrupted }) => { let m = said[who].find((x) => x.id === id); if (!m) said[who].push(m = { id, text: "", entities: [] }); if (delta) { m.text += `${m.text ? " " : ""}${delta.pre}${delta.text}${delta.tail}`; if (delta.entity) m.entities.push(`${delta.entity}:${delta.text}`); } if (interrupted) m.cut = true; };
  engine.on.onUserSpeech = line("client"); engine.on.onAssistantReply = line("agent");
  const fields = []; engine.on.onFieldUpdate = (f) => fields.push(f); engine.on.onError = (e) => errors.push(e.code);
  return { engine, mic, player, log, calls, answers, reply, said, errors, fields, server, posts: () => calls.filter(([m, p]) => m === "POST" && !p.endsWith("/cancel")) };
}
const started = async (s) => { s.server.history = -1; s.answers.push(s.reply("Bonjour. Que puis-je faire ?")); s.engine.start({ voice: true, model: "scratch" }); await until(() => s.log.at(-1) === "listening", "écoute"); };

test("accueil parlé, puis écoute ; pendant la voix, le micro n'écoute que derrière la porte anti-écho", async () => {
  const s = setup();
  s.engine.on.onStateChange = ((f) => (e) => { if (e.state === "speaking") assert.ok(!s.mic.listening || s.mic.gate); f(e); })(s.engine.on.onStateChange);
  await started(s);
  assert.equal(s.mic.gated.length, 1); assert.ok(!s.mic.gate, "après la voix : écoute normale");
  assert.equal(s.player.played.length, 2); assert.equal(s.said.agent[0].text, "Bonjour. Que puis-je faire ?"); assert.ok(s.mic.listening);
  assert.deepEqual(JSON.parse(s.posts()[0][2]), { voice: true, model: "scratch" });
});
test("tour vocal : transcription, carte, réponse, et question entendue", async () => {
  const s = setup(); await started(s);
  const card = { ...CARD, request: { action: "annuler", status: "pending" }, order: { id: "1042" } };
  s.answers.push(s.reply("Votre nom ?", { question: "identity", card }, [{ type: "transcript", text: "Annulez la commande 1042." }]));
  s.mic.onUtterance(new ArrayBuffer(4));
  await until(() => s.mic.listens.length === 2, "seconde écoute");
  assert.equal(s.posts()[1][1], "/api/sessions/s1/audio?heard=true");
  assert.equal(s.said.client[0].text, "Annulez la commande 1042."); assert.deepEqual(s.said.client[0].entities, ["intent:Annulez", "order:1042"]);
  assert.deepEqual(s.fields.filter((f) => f.value && f.field !== "identity").map((f) => f.field), ["request", "order"]);
  assert.ok(s.mic.listens[1] > s.mic.listens[0], "plus de patience pour dicter un numéro");
});
test("interruption : la voix s'arrête et la question n'est pas considérée entendue", async () => {
  const s = setup({ clip: 300 }); await started(s);
  s.answers.push(s.reply("Confirmez-vous l'annulation ? Dites oui ou non."), s.reply("Je repose la question."));
  s.mic.onUtterance(new ArrayBuffer(4)); await until(() => s.log.at(-1) === "speaking", "parole");
  s.engine.interrupt(); assert.equal(s.log.at(-1), "interrupted");
  await until(() => s.mic.listening, "écoute après interruption");
  s.mic.onUtterance(new ArrayBuffer(4)); await until(() => s.posts().length === 3, "envoi");
  assert.match(s.posts()[2][1], /heard=false/); await until(() => s.log.at(-1) === "listening", "fin");
});
test("interrompre pendant que le serveur parle encore : la phrase attend, rien n'est perdu", async () => {
  const s = setup({ clip: 30 }); await started(s);
  s.answers.push(s.reply("Une. Deux. Trois.", { wait: 250 }), s.reply("Compris."));
  s.engine.sendText("bonjour"); await until(() => s.log.at(-1) === "speaking", "parole"); s.engine.interrupt();
  await until(() => s.mic.listening, "écoute"); s.mic.onUtterance(new ArrayBuffer(4));
  assert.equal(s.posts().length, 2); await until(() => s.posts().length === 3, "envoi après la fin du tour");
  await until(() => s.said.agent.at(-1).text === "Compris.", "réponse"); assert.deepEqual(s.errors, []);
});
test("phrase suivante en préparation : l'interface dit réflexion, pas écoute", async () => {
  const s = setup({ clip: 20 }); await started(s); s.log.length = 0;
  s.answers.push(s.reply("Une. Deux.", { wait: 120 })); s.engine.sendText("oui"); await until(() => s.log.at(-1) === "listening", "fin");
  assert.deepEqual(s.log, ["thinking", "speaking", "thinking", "speaking", "thinking", "listening"]);
});
test("bruit refusé : aucun texte inventé affiché", async () => {
  const s = setup(); await started(s);
  s.answers.push(s.reply("Pouvez-vous répéter ?", {}, [{ type: "transcript", text: "Sous-titres", rejected: "texte_invente" }]));
  s.mic.onUtterance(new ArrayBuffer(4)); await until(() => s.mic.listens.length === 2, "écoute"); assert.equal(s.said.client.length, 0);
});
test("mémoire insuffisante : message, puis la même phrase est renvoyée", async () => {
  const s = setup(); await started(s); s.answers.push({ before: [], error: "memory" });
  const voice = new ArrayBuffer(4); s.mic.onUtterance(voice); await until(() => s.errors.length, "erreur");
  assert.deepEqual(s.errors, ["memory"]); assert.equal(s.mic.listening, false);
  s.answers.push(s.reply("D'accord.")); s.server.view = null; s.engine.retry(); await until(() => s.log.at(-1) === "listening", "reprise");
  assert.equal(s.posts().at(-1)[2], voice);
});
test("coupure après traitement : la réponse est reprise, la demande n'est PAS renvoyée", async () => {
  const s = setup(); await started(s);
  s.answers.push({ ...s.reply("C'est fait."), lost: true, audio: [] }); s.engine.sendText("oui"); await until(() => s.errors.length, "coupure");
  assert.deepEqual(s.errors, ["connection"]); const sent = s.posts().length;
  s.engine.retry(); await until(() => s.log.at(-1) === "listening", "reprise");
  assert.equal(s.posts().length, sent); assert.equal(s.said.agent.at(-1).text, "C'est fait."); assert.equal(s.said.client.length, 1);
});
test("serveur arrêté, appel inconnu, son refusé", async () => {
  const s = setup(); await started(s);
  s.answers.push(new TypeError("réseau")); s.engine.sendText("bonjour"); await until(() => s.errors.length === 1, "connexion"); assert.equal(s.errors[0], "connection");
  s.answers.push({ status: 404, code: "session" }); s.server.view = null; s.engine.retry(); await until(() => s.errors.length === 2, "appel"); assert.equal(s.errors[1], "session");
});
test("voix indisponible : le texte complet reste affiché", async () => {
  const s = setup(); await started(s); s.answers.push(s.reply("Votre commande est en attente.", { audio: [] }));
  s.engine.sendText("statut"); await until(() => s.mic.listens.length === 2, "écoute");
  assert.equal(s.said.agent.at(-1).text, "Votre commande est en attente."); assert.deepEqual(s.errors, ["voice"]);
});
test("clavier ouvert : le micro n'écoute pas ; texte refusé pendant la réflexion", async () => {
  const s = setup(); await started(s); s.engine.setManual(true); assert.equal(s.mic.listening, false);
  s.answers.push(s.reply("Bien.", { wait: 60 })); assert.equal(s.engine.sendText(" "), false); assert.equal(s.engine.sendText("oui"), true); assert.equal(s.engine.sendText("non"), false);
  await until(() => s.log.at(-1) === "listening", "fin"); assert.equal(s.mic.listening, false); assert.equal(JSON.parse(s.posts()[1][2]).heard, true);
  s.engine.setManual(false); assert.equal(s.mic.listening, true);
});
test("au revoir : l'appel se termine avec le vrai résultat", async () => {
  const s = setup(); await started(s);
  const order = { id: "1042", products: ["Casque audio"], total_cents: 7900 };
  s.answers.push(s.reply("Au revoir.", { decision: { type: "au_revoir" }, card: { ...CARD, order, executed: ["annuler"] } }));
  s.engine.sendText("au revoir"); await until(() => s.log.at(-1) === "ended", "fin"); assert.equal(s.log.end.outcome, "cancelled"); assert.deepEqual(s.log.end.order, order);
  await sleep(30); assert.equal(s.log.at(-1), "ended");
});
test("raccrocher : plus aucun événement, appel fermé sur le serveur", async () => {
  const s = setup({ clip: 80 }); await started(s); s.answers.push(s.reply("Une. Deux.")); s.engine.sendText("oui"); await until(() => s.log.at(-1) === "speaking", "parole");
  s.engine.stop(); const n = s.log.length, words = JSON.stringify(s.said); await sleep(250);
  assert.equal(s.log.length, n); assert.equal(JSON.stringify(s.said), words); assert.deepEqual(s.calls.at(-1).slice(0, 2), ["DELETE", "/api/sessions/s1"]);
});
test("silence : l'assistante relance ; jamais si la personne parle, écrit ou a coupé son micro", async () => {
  const s = setup({ silence: 60 }); await started(s);
  s.answers.push(s.reply("Êtes-vous toujours là ?")); await until(() => s.posts().length === 2, "relance");
  assert.equal(s.posts()[1][1], "/api/sessions/s1/silence"); await until(() => s.log.at(-1) === "listening", "écoute"); assert.equal(s.said.client.length, 0);
  s.mic.onStart(); await sleep(120); assert.equal(s.posts().length, 2, "la personne parle");
  s.mic.onNoise(); s.engine.setManual(true); await sleep(120); assert.equal(s.posts().length, 2, "elle écrit");
  s.engine.muteMic(true); s.engine.setManual(false); await sleep(120); assert.equal(s.posts().length, 2, "micro coupé");
  s.mic.ready = false; s.engine.muteMic(false); await sleep(120); assert.equal(s.posts().length, 2, "micro jamais ouvert"); s.engine.stop();
});
test("raccrocher pendant l'attente : aucune relance", async () => {
  const s = setup({ silence: 60 }); await started(s); s.engine.stop(); await sleep(120); assert.equal(s.posts().length, 1);
});
test("difficultés répétées : l'aide demandée par le serveur arrive après la réponse", async () => {
  const s = setup(), help = []; s.engine.on.onHelp = (h) => help.push([h, s.log.at(-1)]); await started(s); assert.deepEqual(help, []);
  s.answers.push(s.reply("Vous pouvez écrire.", { help: "keyboard" })); s.engine.sendText("euh"); await until(() => help.length, "aide"); assert.deepEqual(help, [["keyboard", "listening"]]);
});
test("changement de modèle : seul le nom du choix est envoyé", async () => {
  const s = setup(); await started(s); await s.engine.setModel("pretrained");
  assert.deepEqual(s.calls.at(-1), ["PUT", "/api/sessions/s1/models", JSON.stringify({ model: "pretrained" })]);
});
test("code postal épelé par la voix : affiché normalement et masquable", async () => {
  const s = setup(); await started(s); s.answers.push(s.reply("Code postal 2 0 2 5 0. Est-ce exact ?")); s.engine.sendText("voilà"); await until(() => s.mic.listens.length === 2, "écoute");
  assert.equal(s.said.agent.at(-1).text, "Code postal 20250. Est-ce exact ?"); assert.deepEqual(s.said.agent.at(-1).entities, ["postal:20250"]);
});
test("code postal d'une adresse à confirmer : jamais pris pour celui de l'identité", async () => {
  const s = setup(); await started(s); s.answers.push(s.reply("Confirmez-vous 12 rue des Lilas, 20100 Casablanca ?")); s.engine.sendText("voilà"); await until(() => s.mic.listens.length === 2, "écoute");
  assert.deepEqual(s.said.agent.at(-1).entities, []);
});
test("carte : chaque champ est animé seul, et seulement quand sa valeur change", async () => {
  const s = setup(); await started(s);
  const play = async (card) => {
    s.fields.length = 0; s.answers.push(s.reply("Bien.", { card })); const n = s.mic.listens.length;
    s.engine.sendText("suite"); await until(() => s.mic.listens.length > n, "écoute");
    return s.fields.filter((f) => f.field !== "identity" && f.fresh).map((f) => f.field);
  };
  let card = { ...CARD, client_status: "set" };
  const next = (o) => play(card = { ...card, ...o });
  assert.deepEqual(await next({ request: { action: "annuler", status: "pending" } }), ["request"]);
  assert.deepEqual(await next({ order: { id: "1042" } }), ["order"]);
  assert.deepEqual(await next({ client: "Sara Benali", client_status: "confirm" }), ["client"]);
  assert.deepEqual(await next({}), []);
  assert.deepEqual(await next({ client_status: "set" }), []);                        // confirmé : même nom, rien à animer
  assert.equal(s.fields.find((f) => f.field === "client").status, "set");            // mais « à confirmer » disparaît
  assert.deepEqual(await next({ status: "en_attente" }), ["status"]);
  assert.deepEqual(await next({ delivery: "soiree" }), ["delivery"]);
  assert.deepEqual(await next({ request: { action: "annuler", status: "confirm" } }), []);
  assert.deepEqual(await next({ status: "annulee" }), ["status"]);
  assert.deepEqual(await next({ client: null }), []);                                // champ vidé : rien à montrer
});

test("barge-in : une vraie parole pendant la voix la coupe, annule la suite sur le serveur, et la phrase part ensuite", async () => {
  const s = setup({ clip: 300 }); await started(s);
  s.answers.push(s.reply("Confirmez-vous l'annulation de la commande 1042 ? Répondez par oui ou par non.", { wait: 100 }), s.reply("D'accord."));
  s.engine.sendText("je veux annuler"); await until(() => s.log.at(-1) === "speaking" && s.mic.gate, "voix et écoute");
  const played = s.player.played.length;
  s.mic.onSpeech();
  assert.equal(s.log.at(-1), "interrupted");
  assert.ok(s.calls.some(([m, p]) => m === "POST" && p === "/api/sessions/s1/cancel"), "suite de la réponse annulée sur le serveur");
  assert.ok(s.said.agent.at(-1).cut, "réponse marquée interrompue");
  s.mic.onUtterance(new ArrayBuffer(4));
  await until(() => s.posts().some(([, p]) => p.startsWith("/api/sessions/s1/audio")), "phrase envoyée");
  assert.match(s.posts().find(([, p]) => p.startsWith("/api/sessions/s1/audio"))[1], /heard=false/, "la question n'a pas été entendue : un oui ne confirme rien");
  await until(() => s.log.at(-1) === "listening", "réponse suivante");
  assert.ok(!s.said.agent.some((m) => m.cut && m.text.includes("Répondez par oui")), "l'ancienne réponse ne reprend jamais");
  assert.ok(s.player.played.length <= played + 1, "aucune phrase de l'ancienne réponse n'est rejouée");
});
test("pendant la voix, un son court (écho, toux) n'interrompt rien et n'est jamais envoyé", async () => {
  const s = setup({ clip: 200 }); await started(s);
  s.answers.push(s.reply("Une phrase assez longue pour parler un moment."));
  s.engine.sendText("bonjour"); await until(() => s.log.at(-1) === "speaking" && s.mic.gate, "voix");
  const before = s.posts().length;
  s.mic.onUtterance(new ArrayBuffer(4));
  assert.equal(s.posts().length, before); assert.equal(s.log.at(-1), "speaking");
  await until(() => s.log.at(-1) === "listening", "fin normale");
});
test("micro coupé ou clavier ouvert : pas d'écoute pendant la voix", async () => {
  const s = setup({ clip: 60 }); await started(s);
  s.engine.muteMic(true); s.answers.push(s.reply("Bien noté."));
  s.engine.sendText("bonjour"); await until(() => s.log.at(-1) === "listening" && s.posts().length === 2, "fin");
  assert.equal(s.mic.gated.length, 1, "seulement pendant l'accueil, micro encore ouvert");
});
