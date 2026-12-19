/* ====================================================================== ORBE
   Sphère parfaitement ronde remplie d'une matière fluide jaune et orange : le bord ne se déforme jamais, c'est l'intérieur
   qui bouge. WebGL (bruit fractal déformé par lui-même), repli automatique sur Canvas 2D. */
export const STATES = {       // vitesse du fluide, brassage, rotation, tourbillon, lumière, taille, réaction à la voix
  idle:        { speed: .22, warp: .9,  turn: .06, swirl: 0,   dim: 1,    size: 1,    react: 0 },
  listening:   { speed: .40, warp: 1.1, turn: .12, swirl: .2,  dim: 1.04, size: 1.02, react: 1 },
  thinking:    { speed: .55, warp: 1.3, turn: .90, swirl: 1.5, dim: .92,  size: .96,  react: 0 },
  speaking:    { speed: .80, warp: 1.6, turn: .25, swirl: .5,  dim: 1.06, size: 1.03, react: 1 },
  interrupted: { speed: .12, warp: .7,  turn: .02, swirl: 0,   dim: .80,  size: .90,  react: 0 },
};

const VERT = "attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}";
const FRAG = `
precision highp float;
uniform vec2 res; uniform float T, warp, turn, swirl, dim, size, level, dark;
float hash(vec3 p){ p = fract(p * .3183099 + vec3(.71, .113, .419)); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x){
  vec3 i = floor(x), f = fract(x); f = f*f*f*(f*(f*6.-15.)+10.);
  return 2.*mix(mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y),
                mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y), f.z) - 1.;
}
float fbm(vec3 p){ return .64*noise(p) + .27*noise(p*2.03+3.1) + .12*noise(p*4.1+7.7); }
void main(){
  vec2 p = (2.*gl_FragCoord.xy - res) / res * 1.8;                          // 1.0 = rayon nominal
  float r = length(p), R = size * (.93 + level*.07), q = r / R, px = 3.6 / res.x;
  float body = 1. - smoothstep(1. - px*1.5, 1. + px*1.5, q);
  float halo = exp(-max(r - R, 0.) * 3.6) * (.30 + .34*level) * smoothstep(1.78, 1.05, r) * mix(1., 1.2, dark) * dim;
  vec3 glow = mix(vec3(1., .70, .26), vec3(1., .56, .12), dark);
  vec3 col = vec3(0.);
  if (q < 1.02) {
    float z = sqrt(max(0., 1. - q*q));
    float a = turn + swirl * (1. - q) * 1.6, c = cos(a), s = sin(a);
    vec3 n = vec3(p / R, z);
    vec3 m = vec3(mat2(c, -s, s, c) * n.xy * (1.15 - .35*z), z * .7);       // effet de loupe : la matière est DANS la sphère
    vec2 w = vec2(noise(m*1.3 + vec3(0., T*.5, T*.3)), noise(m*1.3 + vec3(5.2, 1.3, -T*.4)));
    vec3 flow = m*1.25 + vec3(w*warp*.8, T*.35);
    float f = fbm(flow), g = fbm(flow*1.5 + vec3(w.yx*warp, 4.));
    float lit = dot(n, normalize(vec3(-.45, .62, .64)));                    // lumière fixe, en haut à gauche
    float tone = f*1.15 + lit*.42 + level*.22;
    col = mix(vec3(.90, .28, .02), vec3(1., .52, .04), smoothstep(-.60, .02, tone));
    col = mix(col, vec3(1., .76, .13), smoothstep(-.02, .46, tone));
    col = mix(col, vec3(1., .93, .58), smoothstep(.42, 1.05, tone));
    col = mix(col, vec3(1., .95, .70), exp(-g*g*46.) * (.34 + .4*level) * z);  // filaments clairs
    col *= mix(vec3(.93, .60, .42), vec3(1.05), smoothstep(-.65, .75, lit));  // ombre chaude : jamais de jaune verdâtre
    col = mix(col, vec3(1., .80, .30), pow(1. - z, 3.) * .75);              // lumière qui traverse le bord
    col += vec3(1., .97, .88) * pow(max(dot(n, normalize(vec3(-.30, .48, .82))), 0.), 20.) * .30;
    col = min(col * vec3(mix(1., dim, .4), dim, dim*dim), 1.);
  }
  gl_FragColor = vec4(col*body + glow*halo*(1.-body), body + halo*(1.-body));
}`;
const UNIFORMS = ["T", "warp", "turn", "swirl", "dim", "size", "level", "dark"];

export function createOrb(host, calm) {
  const now = { ...STATES.idle }, anim = { T: 3, turn: .3, level: 0 };
  let target = "idle", canvas, draw, quality = 1, slow = 0, dark = 0;
  const pixels = () => Math.round(Math.min(host.offsetWidth * 1.8 * Math.min(devicePixelRatio || 1, 2) * quality, 800));
  const breath = () => (calm() ? 1 : 1 + .012 * Math.sin(anim.T * 3));
  const values = () => ({ ...now, T: anim.T, turn: anim.turn, level: anim.level, dark, size: now.size * breath() });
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
    const at = gl.getAttribLocation(prog, "a"); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    const res = gl.getUniformLocation(prog, "res"), u = UNIFORMS.map((k) => [k, gl.getUniformLocation(prog, k)]);
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); draw = canvas2d(); render(); });
    return () => {
      const v = values();
      gl.viewport(0, 0, canvas.width, canvas.height); gl.uniform2f(res, canvas.width, canvas.height);
      for (const [k, place] of u) gl.uniform1f(place, v[k]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
  }
  function canvas2d() {                                            // même sphère, sans shader : nappes de couleur mobiles
    mount();
    const g = canvas.getContext("2d");
    return () => {
      const W = canvas.width, v = values(), R = W / 3.6 * v.size * (.93 + v.level * .07), t = v.T;
      const disc = (x, y, r, stops) => { const k = g.createRadialGradient(x, y, 0, x, y, r); stops.forEach(([o, c]) => k.addColorStop(o, c)); g.fillStyle = k; g.fillRect(-W / 2, -W / 2, W, W); };
      g.clearRect(0, 0, W, W); g.save(); g.translate(W / 2, W / 2); g.globalAlpha = Math.min(1, v.dim);
      disc(0, 0, W / 2, [[.5, `rgba(255,165,60,${.34 + .3 * v.level})`], [1, "rgba(255,165,60,0)"]]);
      g.beginPath(); g.arc(0, 0, R, 0, Math.PI * 2); g.clip(); g.fillStyle = "#f98a12"; g.fillRect(-W / 2, -W / 2, W, W);
      g.save(); g.rotate(v.turn);
      disc(Math.cos(t * .9) * R * .45, Math.sin(t * .7) * R * .4, R * .95, [[0, "rgba(255,200,40,.95)"], [1, "rgba(255,200,40,0)"]]);
      disc(Math.sin(t * .6) * R * .5, Math.cos(t * .8) * R * .5, R * .8, [[0, "rgba(232,80,8,.85)"], [1, "rgba(232,80,8,0)"]]);
      disc(Math.cos(t * .5 + 2) * R * .4, Math.sin(t * 1.1 + 1) * R * .35, R * .55, [[0, "rgba(255,240,170,.9)"], [1, "rgba(255,240,170,0)"]]);
      g.restore();
      disc(-R * .34, -R * .46, R * .5, [[0, "rgba(255,252,236,.6)"], [1, "rgba(255,252,236,0)"]]);
      g.restore();
    };
  }
  function render() { const n = pixels(); if (n && canvas.width !== n) canvas.width = canvas.height = n; draw(); }

  draw = (!/orbe=2d/.test(location.search) && webgl()) || canvas2d();
  return {
    get state() { return target; },
    setState(s) { target = STATES[s] ? s : "idle"; if (calm()) { Object.assign(now, STATES[target]); anim.level = 0; render(); } },
    setDark(v) { dark = v ? 1 : 0; if (calm()) render(); },
    redraw: render,
    step(dt, volume) {                                             // `volume` : voix réelle, 0 à 1
      const goal = STATES[target], ease = 1 - Math.exp(-dt * (target === "interrupted" ? 14 : 4));
      for (const k in now) now[k] += (goal[k] - now[k]) * ease;
      const wanted = volume * now.react;
      anim.level += (wanted - anim.level) * (1 - Math.exp(-dt * (wanted > anim.level ? 16 : 6)));
      anim.T += dt * now.speed * (1 + anim.level * .8); anim.turn += dt * now.turn;
      slow = dt > .024 ? slow + 1 : Math.max(0, slow - .5);        // machine lente : moins de pixels, même mouvement
      if (slow > 40 && quality > .4) { quality *= .75; slow = 0; }
      render();
    },
  };
}
