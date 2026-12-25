/** GLSL versions of the three WGSL programs, for browsers without WebGPU. */

export const quadVert = `#version 300 es
void main() {
  gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0);
}`

const head = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`

/** One fragment per cell: its position and heading live in a texel. */
export const agentsFrag = `${head}
uniform sampler2D agents, trail;
uniform vec2 size;
uniform uint frame;
uniform float sensorAngle, turnAngle, sensorDist, stepSize, crowd, spores;
out vec4 result;

float random(uint seed) {
  uint s = seed * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return float((w >> 22u) ^ w) / 4294967296.0;
}
vec2 wrap(vec2 pos) { return pos - floor(pos / size) * size; }
float smell(vec2 pos, float angle) {
  vec2 q = wrap(pos + vec2(cos(angle), sin(angle)) * sensorDist);
  float v = texelFetch(trail, min(ivec2(q), ivec2(size) - 1), 0).x;
  return v * (2.0 * crowd - v);
}
void main() {
  ivec2 texel = ivec2(gl_FragCoord.xy);
  vec4 a = texelFetch(agents, texel, 0);
  uint id = uint(texel.y * textureSize(agents, 0).x + texel.x);
  float ahead = smell(a.xy, a.z);
  float left = smell(a.xy, a.z - sensorAngle);
  float right = smell(a.xy, a.z + sensorAngle);
  float dice = random(id ^ (frame * 1664525u));
  if (ahead < left && ahead < right) {
    a.z += dice < 0.5 ? turnAngle : -turnAngle;
  } else if (left > ahead && left > right) {
    a.z -= turnAngle;
  } else if (right > ahead && right > left) {
    a.z += turnAngle;
  }
  float speed = stepSize * (0.7 + 0.6 * a.w);
  vec2 moved = wrap(a.xy + vec2(cos(a.z), sin(a.z)) * speed);
  if (dice > 1.0 - spores) moved = vec2(random(id + frame * 7919u), random(id * 31u + frame)) * size * 0.9999;
  result = vec4(moved, mod(a.z, 6.2831853), a.w);
}`

/** Draws every cell as one pixel. Additive blending counts the visits. */
export const visitsVert = `${head}
uniform sampler2D agents;
uniform vec2 size;
void main() {
  int w = textureSize(agents, 0).x;
  vec2 pos = texelFetch(agents, ivec2(gl_VertexID % w, gl_VertexID / w), 0).xy;
  gl_Position = vec4((min(floor(pos), size - 1.0) + 0.5) / size * 2.0 - 1.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}`
export const visitsFrag = `${head}
out vec4 result;
void main() { result = vec4(1.0); }`

export const trailFrag = `${head}
uniform sampler2D trail, visits;
uniform vec2 size, food;
uniform float deposit, decay, foodRadius, foodAmount;
out vec4 result;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy), s = ivec2(size);
  vec2 sum = vec2(0.0);
  for (int j = -1; j <= 1; j++)
    for (int i = -1; i <= 1; i++) sum += texelFetch(trail, (c + ivec2(i, j) + s) % s, 0).xy;
  vec2 blurred = sum / 9.0;
  float d = distance(vec2(c), food) / foodRadius;
  float fresh = blurred.x * decay + texelFetch(visits, c, 0).x * deposit + foodAmount * exp(-d * d * 4.0);
  result = vec4(fresh, blurred.y * 0.985 + fresh * 0.015, 0.0, 1.0);
}`

export const displayFrag = `${head}
uniform sampler2D trail;
uniform vec2 size, light;
uniform float gain, relief;
uniform vec3 colors[5];
out vec4 result;
vec2 at(ivec2 c) { return texelFetch(trail, clamp(c, ivec2(0), ivec2(size) - 1), 0).xy; }
float height(ivec2 c) { return 1.0 - exp(-at(c).x * gain); }
void main() {
  vec2 pos = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
  ivec2 c = ivec2(pos);
  vec2 raw = at(c);
  float h = 1.0 - exp(-raw.x * gain);
  float old = 1.0 - exp(-raw.y * gain * 1.4);
  vec2 slope = vec2(
    height(c + ivec2(-1, 0)) - height(c + ivec2(1, 0)),
    height(c + ivec2(0, -1)) - height(c + ivec2(0, 1)));
  vec3 n = normalize(vec3(slope * relief, 1.0));
  float reach = min(size.x, size.y);
  vec3 l = normalize(vec3((light - pos) / reach, 0.45));
  float diffuse = max(dot(n, l), 0.0);
  float shine = pow(max(dot(n, normalize(l + vec3(0.0, 0.0, 1.0))), 0.0), 48.0);
  float near = exp(-dot(light - pos, light - pos) / (reach * reach * 0.35));
  vec3 body = mix(colors[1] * old, colors[2], smoothstep(0.05, 0.4, h));
  body = mix(body, colors[3], smoothstep(0.3, 0.75, h));
  body = mix(body, colors[4], smoothstep(0.8, 1.05, h));
  vec3 color = colors[0] + body * (0.45 + 0.65 * diffuse) * (0.8 + 0.4 * near);
  color += colors[4] * shine * h * (0.08 + 0.5 * near);
  float grain = fract(sin(dot(pos, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  result = vec4(color + grain / 200.0, 1.0);
}`
