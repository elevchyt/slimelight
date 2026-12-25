struct Params {
  size: vec2u, count: u32, frame: u32,
  sensorAngle: f32, turnAngle: f32, sensorDist: f32, stepSize: f32,
  deposit: f32, decay: f32, foodRadius: f32, foodAmount: f32,
  food: vec2f, crowd: f32, spores: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> before: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> after: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> visits: array<atomic<u32>>;

// Runs once per pixel: blur, fade, then add what the cells just dropped.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.size.x || id.y >= p.size.y) { return; }
  let xs = vec3u(select(id.x - 1u, p.size.x - 1u, id.x == 0u), id.x, (id.x + 1u) % p.size.x);
  let ys = vec3u(select(id.y - 1u, p.size.y - 1u, id.y == 0u), id.y, (id.y + 1u) % p.size.y);
  var sum = vec2f(0.0);
  for (var j = 0; j < 3; j++) {
    for (var i = 0; i < 3; i++) { sum += before[ys[j] * p.size.x + xs[i]]; }
  }
  let blurred = sum / 9.0;
  let here = id.y * p.size.x + id.x;
  let dropped = f32(atomicExchange(&visits[here], 0u)) * p.deposit;
  let d = distance(vec2f(id.xy), p.food) / p.foodRadius;
  let food = p.foodAmount * exp(-d * d * 4.0);
  let fresh = blurred.x * p.decay + dropped + food;
  after[here] = vec2f(fresh, blurred.y * 0.985 + fresh * 0.015);
}
