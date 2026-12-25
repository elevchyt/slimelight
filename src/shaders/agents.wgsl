struct Params {
  size: vec2u, count: u32, frame: u32,
  sensorAngle: f32, turnAngle: f32, sensorDist: f32, stepSize: f32,
  deposit: f32, decay: f32, foodRadius: f32, foodAmount: f32,
  food: vec2f, crowd: f32, spores: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> agents: array<vec4f>;
@group(0) @binding(2) var<storage, read> trail: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> visits: array<atomic<u32>>;

fn random(seed: u32) -> f32 {
  let s = seed * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return f32((w >> 22u) ^ w) / 4294967296.0;
}

fn wrap(pos: vec2f) -> vec2f {
  let size = vec2f(p.size);
  return pos - floor(pos / size) * size;
}

fn index(pos: vec2f) -> u32 {
  let c = min(vec2u(wrap(pos)), p.size - 1u);
  return c.y * p.size.x + c.x;
}

// More trail smells better, until it gets crowded. Past that point it repels.
fn smell(pos: vec2f, angle: f32) -> f32 {
  let v = trail[index(pos + vec2f(cos(angle), sin(angle)) * p.sensorDist)].x;
  return v * (2.0 * p.crowd - v);
}

// Runs once per cell, 256 cells per workgroup.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.count) { return; }
  var a = agents[id.x];

  // 1. Smell the trail ahead, to the left and to the right.
  let ahead = smell(a.xy, a.z);
  let left = smell(a.xy, a.z - p.sensorAngle);
  let right = smell(a.xy, a.z + p.sensorAngle);

  // 2. Turn towards the strongest smell. Pick a side at random on a tie.
  let dice = random(id.x ^ (p.frame * 1664525u));
  if (ahead < left && ahead < right) {
    a.z += select(-p.turnAngle, p.turnAngle, dice < 0.5);
  } else if (left > ahead && left > right) {
    a.z -= p.turnAngle;
  } else if (right > ahead && right > left) {
    a.z += p.turnAngle;
  }

  // 3. Step forward and leave a trail.
  let speed = p.stepSize * (0.7 + 0.6 * a.w);
  var moved = wrap(a.xy + vec2f(cos(a.z), sin(a.z)) * speed);

  // Now and then a cell dies, and a spore lands somewhere else in its place.
  if (dice > 1.0 - p.spores) {
    moved = vec2f(random(id.x + p.frame * 7919u), random(id.x * 31u + p.frame)) * vec2f(p.size) * 0.9999;
  }
  agents[id.x] = vec4f(moved, a.z % 6.2831853, a.w);
  atomicAdd(&visits[index(moved)], 1u);
}
