const $ = selector => document.querySelector(selector);
const canvas = $("canvas");
const gl = canvas.getContext("webgl2", {alpha: false, antialias: true});
if (!gl) throw Error("Enable WebGL 2 to view the field.");

const {sin, cos, PI, hypot} = Math;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const offset = (a, b, t) => a.map((v, i) => v + t * b[i]);
const unit = a => a.map(x => x / hypot(...a));
const cross = ([x,y,z], [a,b,c]) => [y*c-z*b, z*a-x*c, x*b-y*a];
const tilt = scene.slope * PI / 180;
const up = [sin(tilt), 0, cos(tilt)];
const sun = unit([0.63, 0.52, 0.58]);
const across = unit(cross(sun, up));
const lightBasis = [...across, ...cross(sun, across), ...sun];
// Leave space for the furthest downhill foot and the end of the crest.
const stride = 12, tileStart = -5.2, tileCenter = tileStart + stride/2;
const focalLength = 2.05;
const stone = scene.shapes.findIndex(g => g.name === "ball");
const torso = scene.shapes.findIndex(g => g.name === "torso");

function program(vertex, fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, "#version 300 es\nprecision highp float;\n" + source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(p, shader);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  return p;
}

// One instance contains the entire articulated figure and stone. The instance
// buffer only needs a lane origin and a fractional row in the pose texture.
const vertex = `
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 part;  // geom index, lateral offset, material
layout(location=3) in vec4 lane;
uniform highp sampler2D poses;
uniform mat3 camera, light;
uniform vec3 eye, focus;
uniform vec2 lens;
uniform float span;
out vec3 position, n, local, shadow;
flat out vec3 ball;
flat out int material;

vec4 pose(int id) {
  ivec2 uv = ivec2(id, int(lane.z));
  return mix(texelFetch(poses, uv, 0), texelFetch(poses, uv + ivec2(0,1), 0), fract(lane.z));
}
void main() {
  material = int(part.z);
  local = point;
  position = point;
  n = normal;
  ball = vec3(0.);
  if (material == 0) {
    ball.xz = pose(${stone}).xy;
    ball.xy += lane.xy;
  } else if (material > 0) {
    vec4 tr = pose(int(part.x));
    vec2 axis = normalize(tr.zw);
    mat2 rot = mat2(axis, -axis.y, axis.x);
    position.xz = rot * point.xz + tr.xy;
    position.y += part.y;
    n.xz = rot * normal.xz;
    if (material == 2) {
      vec2 spin = vec2(cos(lane.w), sin(lane.w));
      local.xz = mat2(spin, -spin.y, spin.x) * point.xz;
    }
  }
  position.xy += lane.xy;
  shadow = (position - focus) * light / vec3(span, span, -2.*span);
#ifdef DEPTH
  gl_Position = vec4(shadow, 1.);
#else
  vec3 p = (position - eye) * camera;
  gl_Position = vec4(p.xy * lens, p.z - max(.09, .01 * length(eye - focus)), p.z);
#endif
}`;

const depth = program("#define DEPTH\n" + vertex, "void main() {}");
const surface = program(vertex, `
in vec3 position, n, local, shadow;
flat in vec3 ball;
flat in int material;
uniform vec3 eye, sun, focus;
uniform float span;
uniform highp sampler2DShadow shade;
uniform sampler2D grain;
out vec4 color;

float noise(vec2 p) { return texture(grain, p / 256.).r - .5; }
float visibility(float incidence) {
  vec3 uv = shadow * .5 + .5;
  float edge = max(abs(shadow.x), abs(shadow.y));
  // The plain extends beyond the depth range of the shadow camera.
  if (edge >= 1. || abs(shadow.z) >= 1.) return 1.;
  uv.z -= .002 / span + .00024 * (1. - incidence);
  vec2 d = vec2(.55 / float(textureSize(shade, 0).x), 0.);
  float lit = .25 * (texture(shade, uv + d.xyy) + texture(shade, uv - d.xyy)
                   + texture(shade, uv + d.yxy) + texture(shade, uv - d.yxy));
  return mix(lit, 1., smoothstep(.83, 1., edge));
}
void main() {
  vec3 N = normalize(n);
  vec3 V = normalize(eye - position);
  float distanceToEye = length(eye - position);
  float incidence = max(dot(N, sun), 0.);
  float lit = visibility(incidence);
  vec3 base;
  float ao = 1.;
  float specular = 0.;
  if (material <= 0) {
    vec2 p = position.xy;
    float dust = .035*noise(p*.6) + .032*noise(p*6.) + .045*noise(p*55.) + .09*noise(p*270.);
    base = vec3(.91,.838,.716) + dust;
    if (material == 0) {
      vec2 v = p - ball.xy;
      ao -= .68 * exp(-2.8 * dot(v,v));
    }
  } else if (material == 2) {
    vec2 p = local.xy + local.z * vec2(.6,-.7);
    float rock = .048*noise(p*5.) + .048*noise(p*22.) + .085*noise(p*100.) + .16*noise(p*360.);
    base = vec3(.245,.251,.26) + rock;
    ao = .45 + .55 * smoothstep(0., .45, position.z);
    specular = .11;
  } else {
    base = vec3(.96,.285,.10);
    ao = .68 + .32 * smoothstep(0., .2, position.z);
    specular = .28;
  }
  float shine = pow(max(dot(normalize(sun + V), N), 0.), 28.);
  vec3 sky = vec3(.54,.62,.715) * (.8 + .2*N.z);
  vec3 bounce = vec3(.18,.12,.08) * (1. - max(N.z, 0.));
  vec3 rgb = base * (sky + bounce + vec3(.63,.53,.395) * sqrt(incidence)*lit) * ao;
  rgb += specular * shine * lit;
  float haze = 1. - exp(-.009 * max(0.,distanceToEye - max(6., length(eye - focus) - 12.)));
  rgb = mix(rgb, vec3(.966,.905,.802), haze);
  color = vec4(rgb,1.);
}`);

function texture(unit, filter) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter === gl.NEAREST ? gl.NEAREST : gl.LINEAR);
  return tex;
}
const frames = new Float32Array(Uint8Array.from(atob(scene.frames), c => c.charCodeAt(0)).buffer);
const rows = scene.lengths.reduce((sum, length) => sum + length + 1, 0);
if (rows > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw Error("Pose texture exceeds GPU limit");
texture(0, gl.NEAREST);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, scene.shapes.length, rows, 0, gl.RGBA, gl.FLOAT, frames);
texture(1, gl.LINEAR_MIPMAP_LINEAR);
const noise = new Uint8Array(256 * 256);
crypto.getRandomValues(noise);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 256, 256, 0, gl.RED, gl.UNSIGNED_BYTE, noise);
gl.generateMipmap(gl.TEXTURE_2D);

const resolution = 2048;
const shadowMap = texture(2, gl.LINEAR);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, resolution, resolution, 0,
              gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
const framebuffer = gl.createFramebuffer();
gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, shadowMap, 0);
gl.drawBuffers([gl.NONE]);
gl.readBuffer(gl.NONE);
gl.enable(gl.DEPTH_TEST);
gl.enable(gl.CULL_FACE);
gl.clearColor(.966,.905,.802,1);

function mesh(build) {
  const vertices = [], indices = [];
  function quad(a,b,c,d) { indices.push(a,b,c,a,c,d); }
  function add(p, n, id, y, material) {
    vertices.push(...p, ...n, id, y, material);
    return vertices.length / 9 - 1;
  }
  build(add, quad);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
  for (let i=0; i<3; i++) {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 36, 12*i);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
  const instances = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instances);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
  gl.vertexAttribDivisor(3, 1);
  const data = new Float32Array(4096 * 4);
  let count = 0;
  return {
    add(x,y,row,spin) {
      const i = count++ * 4;
      data[i] = x; data[i+1] = y; data[i+2] = row; data[i+3] = spin;
    },
    draw() {
      if (!count) return;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, instances);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STREAM_DRAW, 0, count*4);
      gl.drawElementsInstanced(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0, count);
      count = 0;
    }
  };
}

function figure(sides) {
  return mesh((add, quad) => scene.shapes.forEach(({shape, size, y}, id) => {
    const put = (p, n) => add(p, n, id, y, id === stone ? 2 : 1);
    if (shape === "box") {
      for (let i=0; i<3; i++) for (const sign of [-1,1]) {
        const n = [0,0,0];
        n[i] = sign;
        const face = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v]) => {
          const p = n.slice();
          p[(i+1)%3] = u;
          p[(i+2)%3] = v * sign;
          return put(p.map((x,j) => x*size[j]), n);
        });
        quad(...face);
      }
      return;
    }
    const [radius, half] = size;
    const around = id === stone ? sides : Math.max(5, sides/2);
    const rings = Math.max(1, Math.floor(around / 4));
    let previous;
    for (const end of [-1,1]) for (let j=0; j<=rings; j++) {
      if (end === 1 && j === 0 && !half) continue;
      const lat = (j/rings + (end-1)/2) * PI/2;
      const ring = Array.from({length: around}, (_, k) => {
        const a = k * 2*PI / around;
        const n = [cos(a)*cos(lat), sin(a)*cos(lat), sin(lat)];
        return put([radius*n[0], radius*n[1], radius*n[2] + end*half], n);
      });
      if (previous) for (let k=0; k<around; k++) {
        const next = (k+1)%around;
        quad(previous[k], previous[next], ring[next], ring[k]);
      }
      previous = ring;
    }
  }));
}
const levels = [figure(48), figure(24), figure(12), figure(8)];
function ground(profile, width, material) {
  return mesh((add, quad) => {
    for (let i=1; i<profile.length; i++) {
      const [x,z] = profile[i-1], [X,Z] = profile[i];
      const n = unit([z-Z,0,X-x]);
      const put = (a,b,c) => add([a,b,c], n, 0, 0, material);
      quad(put(x,-width,z), put(X,-width,Z), put(X,width,Z), put(x,width,z));
    }
  });
}
const profile = [[tileStart,0], ...scene.profile, [tileStart+stride,0]];
const tiles = {dense: ground(profile, stride/8, 0), grid: ground(profile, stride/2, 0)};
const plain = ground([[-4000,-.015],[4000,-.015]], 4000, -1);

let time = 0, paused = false, focus, yaw, pitch, radius, following, lanes, side, aerial, tile;
const keys = new Set();
const presets = ["field", "aerial", "follow"];
function populate() {
  const count = Number($("#count").value);
  // Both footprints are square. Dense fits four lanes in one climb length.
  const formation = $("#formation").value;
  tile = tiles[formation];
  const climbs = Math.sqrt(count) / (formation === "dense" ? 2 : 1);
  const width = count / climbs;
  side = climbs * stride;
  const spacing = side / width;
  let seed = 127;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  lanes = [];
  for (let i=0; i<climbs; i++) for (let j=0; j<width; j++) {
    const x = (i + .5)*stride - side/2 - tileCenter;
    const y = (j + .5)*spacing - side/2;
    const clip = Math.floor(random()*scene.lengths.length);
    const start = scene.lengths.slice(0,clip).reduce((a,b) => a+b+1, 0);
    const length = scene.lengths[clip];
    const axis = row => {
      const i = (row * scene.shapes.length + stone)*4;
      return Math.atan2(frames[i+3], frames[i+2]);
    };
    lanes.push({x, y, start, length, phase:random()*length,
      spin:axis(start+length-1)-axis(start)});
  }
  animate();
  preset(1);
}
function coordinate(lane, id) {
  const row = Math.floor(lane.row), f = lane.row-row;
  const i = (row*scene.shapes.length+id)*4;
  return lane.x + (1-f)*frames[i] + f*frames[i+scene.shapes.length*4];
}
function animate() {
  for (const lane of lanes) {
    const tick = lane.phase + time / scene.dt;
    lane.row = lane.start + tick % lane.length;
    lane.angle = Math.floor(tick/lane.length)*lane.spin;
    lane.center = (coordinate(lane, torso) + coordinate(lane, stone)) * .5;
  }
}
function preset(mode, lane) {
  presets.forEach((name, i) => $("#"+name).setAttribute("aria-pressed", i === mode));
  aerial = mode === 1;
  following = null;
  if (mode === 0) {
    focus = [0,0,.7]; yaw = -.53; pitch = .32; radius = 11;
  } else if (mode === 1) {
    focus = [0,0,0]; yaw = 0; pitch = PI/2;
    fitAerial();
  } else if (mode === 2) {
    following = lane || lanes.reduce((a,b) => {
      const dist = l => hypot(l.center-focus[0], l.y-focus[1]);
      return dist(a) < dist(b) ? a : b;
    });
    focus = [following.center, following.y, .76]; yaw = -.16; pitch = .1; radius = 2.85;
  }
}
function fitAerial() {
  // Leave room for the controls below the near edge in either orientation.
  const height = canvas.clientHeight;
  const available = Math.min(canvas.clientWidth*.92, Math.max(height*.6, height-162));
  radius = focalLength * (side/2) * height/available + 2;
}
function pan(dx,dy) {
  preset(-1);
  focus[0] = clamp(focus[0] + cos(yaw)*dx - sin(yaw)*dy, -side/2, side/2);
  focus[1] = clamp(focus[1] + sin(yaw)*dx + cos(yaw)*dy, -side/2, side/2);
  focus[2] = .7;
}
function zoom(factor) {
  aerial = false;
  radius = clamp(radius*factor, 1.25, Math.max(side*4, radius));
}
function camera() {
  const forward = [-sin(yaw)*cos(pitch), cos(yaw)*cos(pitch), -sin(pitch)];
  // Level the camera to the hillside near the zenith, where world up
  // would turn the view sideways and eventually flip the horizon.
  const roll = tilt * clamp((PI/2 - pitch)/.5, 0, 1);
  const right = unit(cross(forward, [sin(roll), 0, cos(roll)]));
  const vertical = cross(right, forward);
  const eye = offset(focus, forward, -radius);
  const lens = [focalLength*canvas.height/canvas.width, focalLength];
  return {eye, forward, right, vertical, lens};
}
function render() {
  const {eye, forward, right, vertical, lens} = camera();
  // Cover the corners of the square inside the unfaded shadow map.
  const span = clamp(radius*1.65, 12, side*.86 + 3);
  for (const shadow of [true,false]) {
    const p = shadow ? depth : surface;
    gl.useProgram(p);
    const uniform = key => gl.getUniformLocation(p, key);
    gl.uniformMatrix3fv(uniform("light"), false, lightBasis);
    gl.uniform3fv(uniform("focus"), focus);
    gl.uniform1f(uniform("span"), span);
    gl.uniform1i(uniform("poses"), 0);
    if (shadow) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.viewport(0,0,resolution,resolution);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix3fv(uniform("camera"), false, [...right,...vertical,...forward]);
      gl.uniform3fv(uniform("eye"), eye);
      gl.uniform3fv(uniform("sun"), sun);
      gl.uniform2fv(uniform("lens"), lens);
      gl.uniform1i(uniform("grain"), 1);
      gl.uniform1i(uniform("shade"), 2);
    }
    for (const l of lanes) {
      const v = [l.center-eye[0], l.y-eye[1], .75-eye[2]];
      const z = dot(v,forward);
      if (shadow) {
        if (Math.abs(l.center-focus[0]) > span*2 || Math.abs(l.y-focus[1]) > span*2) continue;
      } else {
        const outside = r => z < -r || Math.abs(dot(v,right)) > z/lens[0]+r*2 ||
                                         Math.abs(dot(v,vertical)) > z/lens[1]+r*2;
        if (outside(11)) continue;
        tile.add(l.x,l.y,l.row,0);
        if (outside(2.5)) continue;
      }
      const d = shadow ? span*.8 : z;
      levels[d<8 ? 0 : d<20 ? 1 : d<48 ? 2 : 3].add(l.x,l.y,l.row,l.angle);
    }
    for (const level of levels) level.draw();
    if (!shadow) {
      tile.draw();
      plain.add(0,0,0,0);
      plain.draw();
    }
  }
}

function pause() {
  paused = !paused;
  const button = $("#play");
  button.title = (paused ? "Play" : "Pause") + " (Space)";
  button.setAttribute("aria-label", paused ? "Play" : "Pause");
  $("#play path").setAttribute("d", paused ? "M3 1l11 7-11 7z" : "M3 2h3.5v12H3zm6.5 0H13v12H9.5z");
}
$("#play").onclick = pause;
$("#count").onchange = populate;
$("#formation").onchange = populate;
presets.forEach((name,i) => $("#"+name).onclick = () => preset(i));
$("#help").onclick = () => $("#guide").hidden = !$("#guide").hidden;
$("#full").hidden = !document.fullscreenEnabled;
$("#full").onclick = () => document.fullscreenElement ?
  document.exitFullscreen() : document.documentElement.requestFullscreen();

const pointers = new Map();
const separation = () => {
  const [a,b] = pointers.values();
  return hypot(a.clientX-b.clientX,a.clientY-b.clientY);
};
canvas.onpointerdown = e => {
  document.activeElement.blur();
  $("#guide").hidden = true;
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId,e);
};
canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
canvas.onpointermove = e => {
  const prev = pointers.get(e.pointerId);
  if (!prev) return;
  const gap = pointers.size === 2 && separation();
  pointers.set(e.pointerId,e);
  const dx = e.clientX-prev.clientX, dy = e.clientY-prev.clientY;
  if (gap) {
    zoom(gap/Math.max(1,separation()));
  } else if (e.shiftKey || e.buttons === 2) {
    pan(-dx*radius/canvas.clientHeight,dy*radius/canvas.clientHeight);
  } else {
    aerial = false;
    yaw -= dx*.006;
    pitch = clamp(pitch+dy*.006, .015, PI/2);
  }
};
canvas.oncontextmenu = e => e.preventDefault();
canvas.onwheel = e => {
  e.preventDefault();
  zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? .035 : .0025), -.5, .5)));
};
canvas.ondblclick = e => {
  const {eye, forward, right, vertical, lens} = camera();
  let selected, nearest = Infinity;
  for (const lane of lanes) for (const id of [torso, stone]) {
    const v = [coordinate(lane,id)-eye[0],lane.y-eye[1],.75-eye[2]];
    const z = dot(v,forward);
    if (z <= 0) continue;
    const dx = (1 + dot(v,right)*lens[0]/z)*canvas.clientWidth/2-e.clientX;
    const dy = (1 - dot(v,vertical)*lens[1]/z)*canvas.clientHeight/2-e.clientY;
    const score = hypot(dx,dy)*z/canvas.clientHeight;
    if (score < nearest) { nearest = score; selected = lane; }
  }
  if (selected) preset(2, selected);
};
window.onkeydown = e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); pause(); }
  if ("123".includes(k)) preset(Number(k)-1);
  if (k === "r") preset(1);
  if (k === "h") { $("nav").hidden = !$("nav").hidden; $("#guide").hidden = true; }
  if (k === "?") $("#help").click();
  if (k === "escape") { $("#guide").hidden = true; $("nav").hidden = false; }
  keys.add(k);
};
window.onkeyup = e => keys.delete(e.key.toLowerCase());
window.onblur = () => keys.clear();

populate();
let previous = performance.now();
function frame(now) {
  const dt = clamp((now-previous)/1000, 0, .1);
  previous = now;
  const scale = Math.min(devicePixelRatio, 1.5, 1920/canvas.clientWidth);
  const w = Math.round(canvas.clientWidth*scale), h = Math.round(canvas.clientHeight*scale);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  if (aerial) fitAerial();
  if (!paused) {
    time += dt * Number($("#speed").value);
    animate();
  }
  if (following) focus[0] = following.center;
  const dx = keys.has("d") - keys.has("a"), dy = keys.has("w") - keys.has("s");
  if (dx || dy) pan(dx*dt*radius*.6,dy*dt*radius*.6);
  render();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
