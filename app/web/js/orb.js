/* ====================================================================== ORBE
   WebGL (bruit fractal), repli automatique sur Canvas 2D. */
export function createOrb(host, calm) {
  const STATES = {            // vitesse, bords, détail, rotation, tourbillon, lumière, taille
    idle:        { speed: .32, amp: .030, freq: 1.0, turn: .16, swirl: 0,   dim: 1,   size: 1,   react: 0 },
    listening:   { speed: .60, amp: .045, freq: 1.1, turn: .30, swirl: 0,   dim: 1,   size: 1,   react: .5 },
    thinking:    { speed: .50, amp: .035, freq: 1.0, turn: 1.1, swirl: 1,   dim: .88, size: .96, react: 0 },
    speaking:    { speed: 1.25, amp: .085, freq: 1.4, turn: .75, swirl: .25, dim: 1.03, size: 1.02, react: 1 },
    interrupted: { speed: 1.6, amp: .020, freq: 1.0, turn: .40, swirl: .5,  dim: .92, size: .82, react: 0 },
  };
  const VERT = "attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}";
  const FRAG = `
precision highp float;
uniform vec2 res; uniform float T, amp, freq, turn, swirl, dim, size, level, dark;
float hash(vec3 p){ p = fract(p * .3183099 + vec3(.71, .113, .419)); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x){
  vec3 i = floor(x), f = fract(x); f = f*f*f*(f*(f*6.-15.)+10.);
  return 2.*mix(mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y),
                mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y), f.z) - 1.;
}
float fbm(vec3 p){ return .72*noise(p) + .2*noise(p*1.9+3.1) + .05*noise(p*3.7+7.7); }
void main(){
  vec2 p = (2.*gl_FragCoord.xy - res) / res * 1.7;              // 1.0 = rayon nominal
  float r = length(p); vec2 d = p / max(r, 1e-4);
  float edge = noise(vec3(d*freq+4., T*.7)) + .4*noise(vec3(d*freq*2.2-3., T*1.1));
  float R = size * (.92 + amp*(1.+level*1.1)*edge + level*.045);
  float q = r / R, body = 1. - smoothstep(.955, 1.015, q);
  float z = sqrt(max(0., 1. - q*q));
  float a = turn + swirl*(1.-q)*2.4, c = cos(a), s = sin(a);
  vec3 n = vec3(p/R, z); n.xy = mat2(c, -s, s, c) * n.xy;       // le repère tourne : la lumière aussi
  float w = fbm(n*.7 + vec3(0., 0., T*.2));
  float f = fbm(n*.8 + w*.75 + vec3(T*.12, 0., 2.));
  float lit = dot(n, normalize(vec3(.55, .48, .62)));
  vec3 col = mix(vec3(.965,.44,.09), vec3(1.,.79,.16), smoothstep(-.75, .5, f*.9 + lit*.8));
  col = mix(col, vec3(1.,.965,.86), smoothstep(.2, 1.12, lit + f*.45));
  float band = n.y*.95 + .5*n.x*n.x + f*.4 - .12;
  col = mix(col, vec3(1.,.965,.84), exp(-band*band*55.) * .72 * z);      // ruban de lumière
  col = mix(col, vec3(1.,.83,.2), smoothstep(.68, 1., q)*.7);   // liseré doré
  col += vec3(1.,.8,.45) * level * .12 * z;
  col *= vec3(mix(1., dim, .35), dim, dim*dim);                 // « réflexion » : plus sourd mais toujours chaud
  float halo = exp(-max(r-R, 0.)*4.6) * (.34 + .26*level) * mix(1., 1.15, dark) * smoothstep(1.66, 1., r) * dim;
  vec3 hc = mix(vec3(1.,.74,.36), vec3(1.,.6,.18), dark);
  gl_FragColor = vec4(min(col, 1.)*body + hc*halo*(1.-body), body + halo*(1.-body));
}`;
  const now = { ...STATES.idle }, anim = { T: 3, turn: .3, level: 0 };
  let target = "idle", canvas, draw, kick = 0, quality = 1, slow = 0, dark = 0;
  const pixels = () => Math.round(Math.min(host.offsetWidth * 1.7 * Math.min((devicePixelRatio || 1) * 1.2, 2) * quality, 900));
  function mount() { canvas?.remove(); canvas = document.createElement("canvas"); host.append(canvas); }

  function webgl() {
    mount();
    const gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false });
    if (!gl) return null;
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) { const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(prog, sh); }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.bindAttribLocation(prog, 0, "a"); gl.vertexAttribPointer(gl.getAttribLocation(prog, "a"), 2, gl.FLOAT, false, 0, 0);
    const u = {}; for (const k of ["res", "T", "amp", "freq", "turn", "swirl", "dim", "size", "level", "dark"]) u[k] = gl.getUniformLocation(prog, k);
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); draw = canvas2d(); if (calm()) render(); });
    return () => {
      gl.viewport(0, 0, canvas.width, canvas.height); gl.uniform2f(u.res, canvas.width, canvas.height);
      const v = { ...now, T: anim.T, turn: anim.turn, level: anim.level, dark, size: now.size * breath() };
      for (const k in u) if (k !== "res") gl.uniform1f(u[k], v[k]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
  }
  function canvas2d() {                                            // même caractère, sans shader
    mount();
    const g = canvas.getContext("2d");
    return () => {
      const W = canvas.width, R = W / 3.4, size = now.size * breath(), L = anim.level;
      g.clearRect(0, 0, W, W); g.save(); g.translate(W / 2, W / 2);
      const disc = (x, y, r, stops) => { const k = g.createRadialGradient(x, y, 0, x, y, r); stops.forEach(([o, c]) => k.addColorStop(o, c)); g.fillStyle = k; g.fillRect(-W / 2, -W / 2, W, W); };
      disc(0, 0, R * 1.66, [[.5, `rgba(255,180,80,${.4 + .25 * L})`], [1, "rgba(255,180,80,0)"]]);
      g.beginPath();
      for (let i = 0; i <= 120; i++) {
        const a = i / 120 * Math.PI * 2, e = Math.sin(a * 2 + anim.T * 1.3) * .6 + Math.sin(a * 3 - anim.T * 1.7) * .4, r = R * size * (.92 + now.amp * (1 + L) * e + L * .045);
        g.lineTo(Math.cos(a) * r, Math.sin(a) * r);
      }
      g.clip(); g.fillStyle = "#ffc92e"; g.fillRect(-W / 2, -W / 2, W, W); g.rotate(-anim.turn);
      disc(-R * .45, R * .35, R * 1.05, [[0, "rgba(246,112,24,.95)"], [1, "rgba(246,112,24,0)"]]);
      disc(R * .35, -R * .3, R * .95, [[0, "rgba(255,248,226,1)"], [.4, "rgba(255,244,208,.8)"], [1, "rgba(255,240,190,0)"]]);
      g.restore(); canvas.style.filter = "blur(1.5px)"; canvas.style.opacity = now.dim;
    };
  }
  const breath = () => (calm() ? 1 : 1 + .018 * Math.sin(anim.T * 2.6));
  function render() { const n = pixels(); if (n && canvas.width !== n) canvas.width = canvas.height = n; draw(); }

  draw = (!/orbe=2d/.test(location.search) && webgl()) || canvas2d();
  return {
    get state() { return target; },
    setState(s) { target = STATES[s] ? s : "idle"; if (calm()) { Object.assign(now, STATES[target], { size: 1 }); anim.level = 0; render(); } },
    setDark(v) { dark = v ? 1 : 0; if (calm()) render(); },
    kick(v = 1) { kick = Math.max(kick, v); },                     // une syllabe simulée
    redraw: render,
    step(dt, mic) {
      const goal = STATES[target], ease = 1 - Math.exp(-dt * (target === "interrupted" ? 14 : 4.5));
      for (const k in now) now[k] += (goal[k] - now[k]) * ease;
      kick *= Math.exp(-dt * 5.5);
      const wanted = Math.max(kick * (.7 + .3 * Math.sin(anim.T * 23)) * now.react, mic);
      anim.level += (wanted - anim.level) * (1 - Math.exp(-dt * (wanted > anim.level ? 18 : 7)));
      anim.T += dt * now.speed * (1 + anim.level * .5); anim.turn += dt * now.turn;
      slow = dt > .024 ? slow + 1 : Math.max(0, slow - .5);        // machine lente : moins de pixels, même mouvement
      if (slow > 40 && quality > .45) { quality *= .75; slow = 0; }
      render();
    },
  };
}
