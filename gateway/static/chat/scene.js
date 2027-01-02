/**
 * Page d'accueil : un monument posé sur l'eau, éclairé par lancer de rayons (WebGL2).
 *
 * Une image = un chemin de lumière par pixel, tiré au hasard ; les images
 * s'accumulent, donc le grain se dépose comme une photo qui se révèle. À
 * l'arrivée, le soleil glisse jusqu'à l'heure réelle et l'eau se calme, puis tout
 * s'arrête : la scène posée ne consomme plus rien. Bouger la souris décale à peine
 * le regard et relance le calcul un instant. Sans GPU, la page reste unie.
 */

const QUAD = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0, 1); }`;

const TRACE = `#version 300 es
precision highp float;
uniform sampler2D past;
uniform vec2 size, look;
uniform vec3 sun;
uniform float blend, seed, night, time, stir;
out vec4 color;

const float BAY = 3.3, LAST = 6.0;
uint state;
float rnd() {
  state = state * 747796405u + 2891336453u;
  uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float((w >> 22u) ^ w) / 4294967296.0;
}
vec3 sphere() {
  float z = rnd() * 2.0 - 1.0, a = rnd() * 6.2831853;
  return vec3(sqrt(1.0 - z * z) * vec2(cos(a), sin(a)), z);
}

float box(vec3 p, vec3 low, vec3 high) {
  vec3 d = abs(p - (low + high) * 0.5) - (high - low) * 0.5;
  return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0);
}
// Distance signée à un vide en plein cintre : piédroits droits, puis demi-cercle.
float arch(vec2 p, float radius, float spring) {
  return p.y > spring ? length(p - vec2(0, spring)) - radius : abs(p.x) - radius;
}

float map(vec3 p) {
  // La galerie : une voûte rythmée par des arcs, une baie de chaque côté entre deux.
  float z = p.z - clamp(round(p.z / BAY), -LAST, 0.0) * BAY;
  float body = box(p, vec3(-3.3, -1, -LAST * BAY - 0.3), vec3(3.3, 5.75, 0.3));
  float bay = mod(p.z, BAY) - BAY * 0.5;
  float hollow = min(arch(p.xy, 2.25, 2.85), max(arch(vec2(bay, p.y), 0.95, 2.1), 1.6 - abs(p.x)));
  float ribs = max(abs(z) - 0.27, -arch(p.xy, 1.62, 2.65));
  float d = max(body, min(-hollow, ribs));
  d = min(d, max(box(p, vec3(-3.75, -1, -0.27), vec3(3.75, 6.2, 0.3)), -arch(p.xy, 1.62, 2.65)));
  // Le socle affleure.
  d = min(d, box(p, vec3(-3.75, -1, -LAST * BAY - 0.8), vec3(3.75, 0.16, 1.1)));
  // À gauche, un escalier monte de l'eau jusqu'au mur.
  float k = floor((p.x + 9.6) / 0.45);
  for (float i = -1.0; i < 2.0; i++) {
    float n = clamp(k + i, 0.0, 12.0);
    d = min(d, box(p, vec3(-9.6 + n * 0.45, -1, -2.7), vec3(-3.7, (n + 1.0) * 0.32, -0.7)));
  }
  // À droite, une haute dalle percée d'un cercle, et une sphère sur son cube.
  d = min(d, max(box(p, vec3(4.9, -1, -2.9), vec3(8.3, 7.4, -2.2)), 0.98 - length(p.xy - vec2(6.6, 5.45))));
  d = min(d, box(p, vec3(5.3, -1, -0.9), vec3(6.7, 1.0, 0.5)));
  return min(d, length(p - vec3(6.0, 1.62, -0.2)) - 0.62);
}

vec3 normal(vec3 p) {
  vec2 e = vec2(1, -1) * 0.001;
  return normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
}

float march(vec3 from, vec3 dir, float far, int count) {
  float t = 0.0;
  for (int i = 0; i < count; i++) {
    float d = map(from + dir * t);
    if (d < 0.0005 * (1.0 + t)) return t;
    t += d;
    if (t > far) break;
  }
  return -1.0;
}

vec3 sky(vec3 d) {
  float up = max(d.y, 0.0);
  vec3 day = mix(vec3(1.0, 0.72, 0.54), vec3(0.88, 0.80, 0.80), smoothstep(0.0, 0.16, up));
  day = mix(day, vec3(0.27, 0.47, 0.74), smoothstep(0.06, 0.52, up));
  vec3 dusk = mix(vec3(0.86, 0.36, 0.25), vec3(0.42, 0.22, 0.34), smoothstep(0.0, 0.13, up));
  dusk = mix(dusk, vec3(0.035, 0.05, 0.14), smoothstep(0.05, 0.40, up));
  vec3 c = mix(day, dusk, night);
  // La lune se loge dans l'oculus de la dalle ; mesurée à l'écran, elle reste ronde.
  float disc = d.z < 0.0 ? smoothstep(0.0375, 0.0360, length(d.xy / -d.z - vec2(0.414, 0.224))) : 0.0;
  return c + disc * mix(vec3(0.55, 0.50, 0.42), vec3(1.5, 1.25, 1.0), night);
}

vec3 sunColor() {
  float low = 1.0 - smoothstep(0.25, 0.75, sun.y);
  return mix(mix(vec3(1.0, 0.87, 0.70), vec3(1.0, 0.74, 0.50), low) * 2.1, vec3(1.0, 0.50, 0.27) * 1.15, night);
}
// Ombre de palmes hors champ, dessinée dans le plan de la façade, côté soleil.
bool palms(vec2 s) {
  s = vec2(s.x * -sign(sun.x), s.y) - vec2(-5.0 - stir * 0.8, 7.1);
  for (float i = 0.0; i < 4.0; i++) {
    float a = 0.12 + i * 0.36 + (0.02 + stir * 0.10) * sin(time * 1.1 + i * 1.7), len = 6.4 - i * 0.55;
    vec2 q = vec2(s.x * cos(a) - s.y * sin(a), s.x * sin(a) + s.y * cos(a));
    q.y += 0.045 * q.x * q.x;
    if (q.x < 0.0 || q.x > len) continue;
    float side = abs(q.y), wide = 1.15 * pow(sin(3.1416 * (0.08 + 0.92 * q.x / len)), 0.7);
    if (side < 0.035 || side < wide && fract((q.x - side * 1.1) * 2.9) < 0.62 * (1.0 - side / wide) + 0.12) return true;
  }
  return false;
}
vec3 sunlight(vec3 p, vec3 n) {
  vec3 dir = normalize(sun + sphere() * 0.02);
  float facing = dot(n, dir);
  // Les palmes sont 1,6 m devant le mur : la taille du soleil adoucit leur ombre.
  vec2 s = p.xy - dir.xy / dir.z * (p.z - 0.3) + (dir.xy / dir.z - sun.xy / sun.z) * 1.6;
  return facing <= 0.0 || palms(s) || march(p, dir, 30.0, 56) > 0.0 ? vec3(0) : facing * sunColor();
}

// Rides : une houle faible, et les anneaux d'une goutte tombée devant l'arche.
vec3 ripple(vec2 p, float t) {
  float fade = 1.0 / (1.0 + t * 0.05);
  vec2 g = vec2(cos(p.x * 1.7 + p.y * 0.6 + time * 0.8), cos(p.y * 3.1 - p.x * 0.5 + time * 1.1)) * 0.010;
  g += vec2(cos(p.x * 4.3 - p.y * 2.1 - time * 1.3), cos(p.y * 6.7 + p.x * 1.9 - time * 1.6)) * 0.006;
  vec2 from = p - vec2(0, 4.6);
  float r = length(from) + 0.001, front = time * 1.5 - r;
  g += from / r * sin(front * 6.0) * exp(-abs(front - 1.2) * 0.9) * 0.05 * smoothstep(0.0, 0.6, front);
  return normalize(vec3(-g.x * fade * (0.32 + stir), 1, -g.y * fade * (0.32 + stir)));
}

void main() {
  state = uint(gl_FragCoord.x) * 1973u + uint(gl_FragCoord.y) * 9277u + uint(seed) * 26699u + 1u;
  vec2 uv = (gl_FragCoord.xy + vec2(rnd(), rnd()) - 0.5 * size) / min(size.y, size.x * 1.25);
  vec3 eye = vec3(look.x * 1.5, 1.75 + look.y * 0.35, 13.5);
  vec3 dir = normalize(vec3(uv.x - eye.x / 13.5 * 1.12, uv.y - 0.03 - look.y * 0.026, -1.12));
  vec3 plaster = mix(vec3(0.92, 0.735, 0.63), vec3(0.86, 0.72, 0.68), night);

  vec3 light = vec3(0), through = vec3(1), p = eye, ray = dir;
  for (int leg = 0; leg < 3; leg++) {
    float t = march(p, ray, 70.0, leg == 0 ? 150 : 72);
    float water = ray.y < 0.0 ? -p.y / ray.y : -1.0;
    bool wet = water > 0.0 && (t < 0.0 || water < t);
    if (leg == 0) {
      // Poussière dans la galerie : un point au hasard sur le rayon, éclairé ou non.
      float a = (0.3 - p.z) / ray.z, b = min(wet ? water : (t < 0.0 ? 40.0 : t), 40.0);
      if (b > a) {
        vec3 q = p + ray * mix(a, b, rnd());
        if (abs(q.x) < 2.2 && q.y < 5.1 && march(q, sun, 14.0, 40) < 0.0) light += sunColor() * (b - a) * 0.011;
      }
    }
    if (wet) {
      p += ray * water;
      vec3 n = ripple(p.xz, water);
      float f = 0.10 + 0.90 * pow(1.0 - max(dot(-ray, n), 0.0), 3.0);
      vec3 body = mix(vec3(0.46, 0.58, 0.62), vec3(0.035, 0.045, 0.085), night);
      vec3 away = reflect(ray, n);
      away.y = abs(away.y) + 0.001;
      // Au loin, l'eau et le ciel se confondent.
      float mist = smoothstep(18.0, 65.0, water);
      light += through * mix(body * (1.0 - f), sky(vec3(ray.x, 0, ray.z)), mist);
      through *= f * (1.0 - mist);
      ray = normalize(away);
      p.y = 0.002;
      continue;
    }
    if (t < 0.0) { light += through * sky(ray); through = vec3(0); break; }
    p += ray * t;
    vec3 n = normal(p);
    p += n * 0.004;
    // Le sol poli de la galerie renvoie un peu de l'image aux angles rasants.
    if (n.y > 0.9 && p.y < 0.2 && rnd() < 0.04 + 0.5 * pow(1.0 - max(dot(-ray, n), 0.0), 4.0)) {
      ray = normalize(reflect(ray, n) + sphere() * 0.03);
      continue;
    }
    through *= plaster;
    light += through * sunlight(p, n);
    ray = normalize(n + sphere() * 0.999);
  }
  // Les rebonds suivants sont approchés par une lumière ambiante.
  light += through * mix(vec3(0.27, 0.24, 0.25), vec3(0.07, 0.05, 0.075), night);
  color = vec4(mix(texelFetch(past, ivec2(gl_FragCoord.xy), 0).rgb, min(light, 5.0), blend), 1);
}`;

const DEVELOP = `#version 300 es
precision highp float;
uniform sampler2D past;
uniform float night;
out vec4 color;
void main() {
  vec3 c = 1.0 - exp(-texelFetch(past, ivec2(gl_FragCoord.xy), 0).rgb * mix(1.32, 1.2, night));
  c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
  // Tramage : sans lui, les dégradés des murs se découpent en bandes.
  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  color = vec4(c + (n - 0.5) / 255.0, 1);
}`;

const TRAVEL = 9000; // durée du glissement de la lumière, en ms
const SETTLE = 400; // images accumulées une fois le soleil posé
const MAX_PIXELS = 1.3e6;

/** Soleil de 8 h (à gauche, bas) à 18 h (à droite, bas), un peu en avant de la façade. */
function sunAt(hour) {
  const day = (Math.min(Math.max(hour, 8), 18) - 13) / 5;
  // Près de midi, la lumière tomberait à pic et n'entrerait plus : elle garde un biais.
  const side = Math.abs(day) < 0.6 ? (day < 0 ? -0.6 : 0.6) : day;
  const v = [side * 1.5, 1.45 - Math.abs(side) * 0.75, 0.42];
  const length = Math.hypot(...v);
  return v.map((x) => x / length);
}

/** `isDark` : dit si la page est en thème sombre, relu à chaque image. */
export function createScene(canvas, isDark) {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, preserveDrawingBuffer: true, failIfMajorPerformanceCaveat: true });
  if (!gl?.getExtension("EXT_color_buffer_float")) return null;
  // Un GPU émulé ferait tourner tout le calcul sur le processeur du visiteur.
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  if (/swiftshader|llvmpipe|softpipe|software|basic render/i.test(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER))) return null;

  const program = (fragment) => {
    const built = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, QUAD], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(built, shader);
    }
    gl.linkProgram(built);
    return { built, at: (name) => gl.getUniformLocation(built, name) };
  };
  const trace = program(TRACE);
  const develop = program(DEVELOP);
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  let linked = false;
  canvas.addEventListener("webglcontextlost", () => { canvas.hidden = true; });

  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let quality = 1;
  let buffers = [];
  let frame = 0;
  let count = 0;
  let settled = 0;
  let began = 0;
  let last = 0;
  let slow = 0;
  let night = 0;
  const look = { x: 0, y: 0, toX: 0, toY: 0 };

  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    const scale = Math.min(devicePixelRatio, Math.sqrt(MAX_PIXELS / (w * h || 1))) * quality;
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    for (const { texture, target } of buffers) { gl.deleteTexture(texture); gl.deleteFramebuffer(target); }
    buffers = [0, 1].map(() => {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, canvas.width, canvas.height);
      const target = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      return { texture, target };
    });
    gl.viewport(0, 0, canvas.width, canvas.height);
    count = settled = 0;
  }

  function draw(now) {
    frame = requestAnimationFrame(draw);
    if (!linked) {
      // Interroger un programme trop tôt fige la page le temps de sa compilation.
      const both = [trace.built, develop.built];
      if (parallel && !both.every((p) => gl.getProgramParameter(p, parallel.COMPLETION_STATUS_KHR))) return;
      if (!both.every((p) => gl.getProgramParameter(p, gl.LINK_STATUS))) { canvas.hidden = true; return stop(); }
      linked = true;
      if (began > 0) began = now;
    }
    // Machine lente : moins de pixels plutôt qu'une page qui rame.
    if (last && now - last > 45 && now - last < 1000 && ++slow > 8 && quality > 0.4) {
      quality *= 0.7;
      slow = 0;
      resize();
    }
    last = now;
    const progress = still.matches ? 1 : Math.min((now - began) / TRAVEL, 1);
    const date = new Date();
    const hour = date.getHours() + date.getMinutes() / 60;
    // Trois heures de soleil en neuf secondes, qui ralentissent avant de se poser.
    const lag = 3 * (1 - progress) ** 3;
    const from = Math.min(Math.max(hour, 8), 18);
    look.x += (look.toX - look.x) * 0.05;
    look.y += (look.toY - look.y) * 0.05;
    // Changer de thème fait tomber la nuit, ou lever le jour, en une seconde environ.
    const dark = isDark() ? 1 : 0;
    night = still.matches || Math.abs(dark - night) < 0.004 ? dark : night + (dark - night) * 0.06;
    const moving = night !== dark || Math.hypot(look.toX - look.x, look.toY - look.y) > 0.002;
    settled = progress === 1 && !moving ? settled + 1 : 0;
    const [source, goal] = count % 2 ? [buffers[1], buffers[0]] : buffers;

    gl.useProgram(trace.built);
    gl.bindTexture(gl.TEXTURE_2D, source.texture);
    gl.bindFramebuffer(gl.FRAMEBUFFER, goal.target);
    gl.uniform3f(trace.at("sun"), ...sunAt(from > 13 ? from - lag * 0.6 : from + lag * 0.6));
    gl.uniform2f(trace.at("size"), canvas.width, canvas.height);
    gl.uniform2f(trace.at("look"), look.x, look.y);
    gl.uniform1f(trace.at("time"), progress * TRAVEL / 1000);
    gl.uniform1f(trace.at("stir"), (1 - progress) ** 2);
    gl.uniform1f(trace.at("blend"), Math.max(1 / (count + 1), 1 / (settled + (moving ? 8 : 16))));
    gl.uniform1f(trace.at("seed"), count);
    gl.uniform1f(trace.at("night"), night);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.useProgram(develop.built);
    gl.bindTexture(gl.TEXTURE_2D, goal.texture);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.uniform1f(develop.at("night"), night);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    count++;
    if (count === 6) canvas.classList.add("ready");
    if (settled > SETTLE) stop();
  }

  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
  }

  /** `travel` : rejoue le glissement de la lumière, sinon recalcule l'image posée. */
  function start(travel = true) {
    stop();
    began = travel ? performance.now() : -Infinity;
    last = slow = 0;
    night = isDark() ? 1 : 0;
    resize();
    frame = requestAnimationFrame(draw);
  }

  /** Reprend le calcul d'une image posée, si elle est à l'écran. */
  function wake() {
    if (frame || !count || !canvas.clientWidth) return;
    last = settled = 0;
    frame = requestAnimationFrame(draw);
  }

  addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || still.matches || !canvas.clientWidth) return;
    look.toX = event.clientX / innerWidth * 2 - 1;
    look.toY = 1 - event.clientY / innerHeight * 2;
    wake();
  }, { passive: true });

  return { start, stop, wake };
}
