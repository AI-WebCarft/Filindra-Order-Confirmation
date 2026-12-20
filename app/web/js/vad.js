/* ====================================================================== DÉTECTION DE PAROLE
   Quand la personne commence et finit de parler, d'après le volume seulement. Calcul pur, sans micro ni page. */
const START_MS = 80;        // plus court : clic, souffle
const VOICED_MS = 140;      // « oui » dure environ 200 ms
const BEFORE_MS = 400;      // son gardé avant le début détecté : la première syllabe n'est pas coupée
const AFTER_MS = 250;
const FLOOR_MS = 3000;      // le bruit de fond est le volume le plus bas des 3 dernières secondes
const MAX_MS = 28000;       // limite du serveur : 30 s
const SPEECH_MS = 350;      // parole pendant la voix de l'assistante : plus qu'un « hm » ou une toux avant de l'interrompre
const FACTOR = 3, LOWEST = .006, HIGHEST = .04;

export const rms = (x) => { let s = 0; for (const v of x) s += v * v; return Math.sqrt(s / (x.length || 1)); };

export function createDetector(rate, patience = 900) {
  let recent = [], floor = LOWEST / FACTOR, before = [], parts = null, hot = 0, voiced = 0, quiet = 0, total = 0, level0 = 0, told = false;
  const join = (list) => { const out = new Float32Array(list.reduce((n, x) => n + x.length, 0)); let at = 0; for (const x of list) { out.set(x, at); at += x.length; } return out; };
  const threshold = () => Math.min(HIGHEST, Math.max(LOWEST, floor * FACTOR));
  function reset() { before = []; parts = null; hot = voiced = quiet = total = 0; told = false; }
  return {
    reset,
    set patience(ms) { patience = ms; },
    get speaking() { return !!parts; },
    get threshold() { return threshold(); },
    /* bloc de son → null, "start", "speech" (parole franche : plus de 350 ms), "noise" (bruit trop court, oublié) ou la
       phrase complète (Float32Array). `gate` : niveau minimal en plus du bruit de fond (écho de la voix de l'assistante). */
    push(block, gate = 0) {
      const ms = block.length / rate * 1000, volume = rms(block);
      recent.push([volume, ms]); let kept = 0;
      for (let i = recent.length - 1; i >= 0; i--) { kept += recent[i][1]; if (kept > FLOOR_MS) { recent = recent.slice(i + 1); break; } }
      if (recent.length >= 4) { floor = Infinity; for (let i = 3; i < recent.length; i++) floor = Math.min(floor, (recent[i][0] + recent[i - 1][0] + recent[i - 2][0] + recent[i - 3][0]) / 4); }
      if (!parts) {
        before.push(block);
        while (before.length > 1 && (before.length - 1) * ms > BEFORE_MS) before.shift();
        hot = volume > Math.max(threshold(), gate) ? hot + ms : Math.max(0, hot - ms);
        if (hot < START_MS) return null;
        parts = before; before = []; voiced = hot; quiet = 0; total = parts.length * ms; level0 = Math.max(threshold(), gate);
        return "start";
      }
      parts.push(block); total += ms;
      if (volume > Math.max(Math.min(level0, threshold()) * .6, gate)) { voiced += ms; quiet = 0; } else quiet += ms;
      if (!told && voiced >= SPEECH_MS) { told = true; return "speech"; }
      if (quiet < patience && total < MAX_MS) return null;
      const enough = voiced >= VOICED_MS, drop = Math.max(0, Math.floor((quiet - AFTER_MS) / ms));
      const said = join(drop ? parts.slice(0, -drop) : parts);
      reset();
      return enough ? said : "noise";
    },
  };
}

/* WAV mono 16 bits */
export function wav(samples, rate) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2)), text = (at, s) => [...s].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); out.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt "); out.setUint32(16, 16, true);
  out.setUint16(20, 1, true); out.setUint16(22, 1, true); out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true);
  out.setUint16(32, 2, true); out.setUint16(34, 16, true); text(36, "data"); out.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return out.buffer;
}
