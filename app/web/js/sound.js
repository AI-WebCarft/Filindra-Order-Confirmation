/* ====================================================================== SON, MICRO, VIBRATION */
export const Sound = (() => {
  let ctx, analyser, stream, data, enabled = false;
  const context = () => (ctx ??= new (window.AudioContext || window.webkitAudioContext)());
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
    async openMic() {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("mic");
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      analyser = context().createAnalyser(); analyser.fftSize = 512; data = new Uint8Array(analyser.fftSize);
      await ctx.resume();
      ctx.createMediaStreamSource(stream).connect(analyser);      // jamais relié aux haut-parleurs ni enregistré
    },
    closeMic() { stream?.getTracks().forEach((x) => x.stop()); stream = analyser = null; },
    get micOpen() { return !!analyser; },
    micLevel() {                                                   // volume efficace, 0 à 1
      if (!analyser) return 0;
      analyser.getByteTimeDomainData(data);
      let sum = 0; for (const v of data) sum += (v - 128) ** 2;
      return Math.min(1, Math.sqrt(sum / data.length) / 26);
    },
  };
})();
