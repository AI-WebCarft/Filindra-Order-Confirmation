/* ======================================================================
   MOTEUR : le seul lien entre l'interface et le serveur.

   Méthodes    start({ lang })  stop()  interrupt()  sendText(texte)
               setManual(bool)  setPaused(bool)  retry()  loadModel(id) -> Promise
   Événements  onUserSpeech     { id, delta: { pre, text, entity, tail } } puis { id, final: true }
               onAssistantReply idem, plus { id, final: true, interrupted: true }
               onFieldUpdate    { field, value, status: "set" | "confirm" | "pending", source }
               onStateChange    { state: idle|listening|thinking|speaking|interrupted|ended, outcome }
               onError          { code: "connection" }

   Le serveur n'est pas encore branché (docs : étapes 3 et 4 de l'intégration). En attendant, ce moteur
   signale la connexion absente ; il ne simule JAMAIS de conversation.
   ====================================================================== */
export function createEngine() {
  const on = { onUserSpeech() {}, onAssistantReply() {}, onFieldUpdate() {}, onStateChange() {}, onError() {} };
  let run = 0;
  const unavailable = (id) => setTimeout(() => { if (id === run) on.onError({ code: "connection" }); });
  return {
    on,
    start() { unavailable(++run); },
    stop() { run++; },
    interrupt() {},
    sendText() {},
    setManual() {},
    setPaused() {},
    async retry() { unavailable(run); },
    async loadModel() {},
  };
}
