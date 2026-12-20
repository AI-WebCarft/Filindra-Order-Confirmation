import { test } from "node:test";
import assert from "node:assert/strict";
import { createDetector, wav } from "../../app/web/js/vad.js";

const RATE = 48000;
/* morceaux [durée en ms, volume efficace] → événements */
function run(parts, patience) {
  const d = createDetector(RATE, patience), out = []; let left = [], time = 0, seed = 1;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 * 2 - 1;
  for (const [ms, level] of parts) for (let i = 0; i < ms * RATE / 1000; i++) {
    left.push(rnd() * level * Math.sqrt(3));
    if (left.length === 1024) { time += 1024 / RATE * 1000; const e = d.push(Float32Array.from(left)); left = []; if (e) out.push(e instanceof Float32Array ? { ms: e.length / RATE * 1000, at: time } : e); }
  }
  return out;
}
test("une phrase est rendue entière, début compris", () => {
  const [start, speech, said, ...rest] = run([[1500, .001], [1200, .08], [1500, .001]]);
  assert.equal(start, "start"); assert.equal(speech, "speech", "parole franche signalée"); assert.equal(rest.length, 0);
  assert.ok(said.ms > 1200 + 250 && said.ms < 1200 + 800, `${said.ms}`);
  assert.ok(said.at - 2700 > 850 && said.at - 2700 < 1050, "fin détectée après environ 0,9 s de silence");
});
test("un oui bref suffit, un clic ne suffit pas", () => {
  assert.equal(run([[800, .001], [200, .06], [1500, .001]]).length, 2);
  assert.deepEqual(run([[800, .001], [40, .2], [1500, .001]]), []);
  assert.deepEqual(run([[800, .001], [110, .2], [1500, .001]]).filter((e) => e !== "start"), ["noise"]);
});
test("un bruit de fond constant n'est pas une parole, la voix au-dessus l'est", () => {
  assert.deepEqual(run([[300, .001], [6000, .004]]), []);
  assert.equal(run([[4000, .006], [1000, .09], [1500, .006]]).filter((e) => e.ms).length, 1);
});
test("une pause entre deux chiffres ne coupe pas la dictée", () => {
  const dictation = [[800, .001], [400, .08], [1100, .001], [400, .08], [2000, .001]];
  assert.equal(run(dictation, 1400).filter((e) => e.ms).length, 1);
  assert.equal(run(dictation, 900).filter((e) => e.ms).length, 2);
});
test("jamais plus que la limite du serveur", () => {
  const long = run([[500, .001], [40000, .03]]).filter((e) => e.ms);
  assert.ok(long.length >= 1 && long.every((e) => e.ms <= 28100));
});
test("pendant la voix de l'assistante : son écho reste sous la porte, une vraie parole la dépasse", () => {
  const d = createDetector(RATE), block = (level) => Float32Array.from({ length: 1024 }, (_, i) => (i % 2 ? 1 : -1) * level);
  const events = (level, gate, n = 40) => { d.reset(); const out = []; for (let i = 0; i < n; i++) { const e = d.push(block(level), gate); if (e && !(e instanceof Float32Array)) out.push(e); } return out; };
  assert.deepEqual(events(.03, .05), [], "écho à 0,03 sous une porte à 0,05 : rien");
  assert.deepEqual(events(.12, .05).slice(0, 2), ["start", "speech"], "parole à 0,12 : interruption");
  assert.deepEqual(events(.12, .05, 5), ["start"], "moins de 350 ms : pas encore une interruption");
});
test("WAV lisible", () => {
  const v = new DataView(wav(Float32Array.from([0, 1, -1, 2]), RATE));
  assert.equal(v.byteLength, 52); assert.equal(v.getUint32(24, true), RATE); assert.equal(v.getInt16(46, true), 32767); assert.equal(v.getInt16(50, true), 32767);
});
