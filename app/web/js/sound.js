/* ====================================================================== SONS, MICRO, LECTURE DE LA VOIX */
import { createDetector, rms, wav } from "./vad.js";

let ctx;
const context = () => (ctx ??= new (window.AudioContext || window.webkitAudioContext)());

/* sons brefs de l'interface et vibration */
export const Sound = (() => {
  let enabled = false;
  function tone(freq, at, len) {
    const c = context(), o = c.createOscillator(), g = c.createGain(), s = c.currentTime + at;
    o.frequency.value = freq;
    g.gain.setValueAtTime(0, s); g.gain.linearRampToValueAtTime(.035, s + .03); g.gain.exponentialRampToValueAtTime(.0001, s + len);
    o.connect(g).connect(c.destination); o.start(s); o.stop(s + len);
  }
  return {
    get enabled() { return enabled; },
    toggle() { enabled = !enabled; if (enabled) this.play("start"); },
    play(kind) {
      if (navigator.userActivation?.hasBeenActive) navigator.vibrate?.(kind === "cut" ? 8 : 14);
      if (!enabled) return;
      try { if (kind === "start") { tone(523, 0, .35); tone(784, .11, .5); } else if (kind === "end") { tone(659, 0, .35); tone(440, .12, .55); } } catch { /* audio indisponible */ }
    },
  };
})();

/* Micro : le son n'est gardé, en mémoire, que pendant l'écoute, et oublié dès qu'il est envoyé au serveur local. */
export function createMic() {
  let stream, node, source, detector, level = 0, listening = false, muted = false, from = 0;
  const mic = {
    onStart() {}, onNoise() {}, onUtterance() {}, onLost() {},
    async open() {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("mic");
      const c = context(), got = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      try {
        await c.resume();
        await c.audioWorklet.addModule(new URL("../worklet/capture.js", import.meta.url));
      } catch (e) { got.getTracks().forEach((x) => x.stop()); throw e; }
      mic.close();
      stream = got; detector = createDetector(c.sampleRate);
      node = new AudioWorkletNode(c, "capture", { numberOfOutputs: 0 });
      node.port.onmessage = ({ data }) => heard(data);
      source = c.createMediaStreamSource(stream); source.connect(node);           // jamais relié aux haut-parleurs
      stream.getAudioTracks()[0].addEventListener("ended", () => { if (stream === got) { mic.close(); mic.onLost(); } });
    },
    close() {
      stream?.getTracks().forEach((x) => x.stop()); source?.disconnect(); if (node) node.port.onmessage = null;
      stream = node = source = detector = null; level = 0; listening = muted = false;
    },
    get ready() { return !!stream; },
    get level() { return Math.min(1, level * 5); },                              // 0 à 1, pour l'orbe
    get muted() { return muted; },
    set muted(v) { muted = v; level = 0; stream?.getAudioTracks().forEach((x) => { x.enabled = !v; }); detector?.reset(); },
    /* `patience` : silence qui termine la phrase ; `delay` : laisse s'éteindre la fin de la voix de l'assistante */
    listen(patience, delay = 250) { if (detector) { detector.reset(); detector.patience = patience; } from = performance.now() + delay; listening = true; },
    pause() { listening = false; detector?.reset(); },
  };
  function heard(block) {
    if (muted) return;
    level = level * .6 + rms(block) * .4;
    if (!listening || performance.now() < from) return;
    const result = detector.push(block);
    if (result === "start") mic.onStart();
    else if (result === "noise") mic.onNoise();
    else if (result instanceof Float32Array) { listening = false; mic.onUtterance(wav(result, ctx.sampleRate)); }
  }
  return mic;
}

/* Voix de l'assistante */
export function createPlayer() {
  let analyser, data, node;
  return {
    async load(bytes) { return context().decodeAudioData(bytes); },
    /* joue jusqu'au bout ; renvoie false si la lecture a été arrêtée */
    async play(buffer) {
      const c = context(); await c.resume();
      if (!analyser) { analyser = c.createAnalyser(); analyser.fftSize = 1024; data = new Float32Array(1024); analyser.connect(c.destination); }
      return new Promise((done) => {
        const n = node = c.createBufferSource(); n.buffer = buffer; n.connect(analyser);
        n.onended = () => { n.disconnect(); if (node === n) node = null; done(!n.cut); };
        n.start();
      });
    },
    stop() { if (node) { node.cut = true; node.stop(); } },
    get level() { if (!node) return 0; analyser.getFloatTimeDomainData(data); return Math.min(1, rms(data) * 5); },
  };
}
