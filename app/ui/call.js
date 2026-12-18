// VoiceSecretary – états de l'orbe, minuteur d'appel, pause quand la page est cachée.
// Aucun appel réseau, aucune boucle de calcul : seuls des attributs et des classes changent.
() => {
  const STATES = ["idle", "listening", "thinking", "speaking", "error"];
  const CAPTIONS = { idle: "", listening: "Écoute…", thinking: "Traitement…", speaking: "", error: "Un problème est survenu" };
  let errorTimer = null, callStart = null, tick = null;

  const orb = () => document.getElementById("vs-orb");
  function set(state) {
    if (!STATES.includes(state)) return;
    const o = orb();
    if (!o) return;
    clearTimeout(errorTimer);
    o.dataset.state = state;
    const c = document.getElementById("vs-orb-caption");
    if (c) c.textContent = CAPTIONS[state];
    if (state === "error") errorTimer = setTimeout(() => set("idle"), 5000);
  }

  function replyAudio() {
    return document.querySelector("#vs-reply audio");
  }
  // Après une réponse : la lecture automatique de la réponse vocale fera passer en « parole » ;
  // sans audio (synthèse refusée, par exemple), retour à l'attente.
  function afterReply() {
    setTimeout(() => {
      const a = replyAudio();
      if (!a || a.paused) set("idle");
    }, 700);
  }

  // Écoute de la réponse vocale : l'élément audio est recréé par Gradio, on s'y rattache à chaque fois
  function watchReply() {
    const a = replyAudio();
    if (a && !a.dataset.vsWatched) {
      a.dataset.vsWatched = "1";
      a.addEventListener("play", () => set("speaking"));
      a.addEventListener("ended", () => set("idle"));
      a.addEventListener("pause", () => { if (orb() && orb().dataset.state === "speaking") set("idle"); });
    }
  }
  // Erreur : Gradio affiche un message « Error » (gr.Error côté serveur). Les avertissements ne comptent pas.
  // (Le crochet .failure() de Gradio 6.32 ne se déclenche pas pour un événement sans fonction serveur.)
  function isError(node) {
    if (!(node instanceof Element)) return false;
    const cls = (el) => typeof el.className === "string" && /(^|\s|-)error(\s|$)/.test(el.className);
    return cls(node) || !!node.querySelector("[class*='error']") || /^\s*Error\b/.test(node.textContent || "");
  }
  new MutationObserver((records) => {
    watchReply();
    for (const r of records) {
      if (r.target.closest && r.target.closest(".toast-wrap") && [...r.addedNodes].some(isError)) set("error");
    }
  }).observe(document.body, { childList: true, subtree: true });

  function renderTimer() {
    const el = document.getElementById("vs-live");
    if (!el) return;
    const label = el.querySelector(".vs-live-text");
    if (callStart === null) { el.classList.remove("vs-on"); label.textContent = "Hors ligne"; return; }
    const s = Math.floor((Date.now() - callStart) / 1000);
    el.classList.add("vs-on");
    label.textContent = `En direct · ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }
  function startCall() { callStart = Date.now(); clearInterval(tick); tick = setInterval(renderTimer, 1000); renderTimer(); set("idle"); }
  function endCall() { callStart = null; clearInterval(tick); renderTimer(); set("idle"); }

  // Page cachée (autre onglet du navigateur, fenêtre réduite) : animations en pause
  const pause = () => document.documentElement.classList.toggle("vs-paused", document.hidden);
  document.addEventListener("visibilitychange", pause);
  pause();

  window.vsOrb = { set, afterReply, startCall, endCall };
}
