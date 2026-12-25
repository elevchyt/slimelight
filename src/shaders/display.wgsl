struct Look {
  size: vec2f, light: vec2f,
  gain: f32, relief: f32, pad: vec2f,
  colors: array<vec4f, 5>,
}

@group(0) @binding(0) var<uniform> k: Look;
@group(0) @binding(1) var<storage, read> trail: array<vec2f>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn at(c: vec2i) -> vec2f {
  let q = clamp(c, vec2i(0), vec2i(k.size) - 1);
  return trail[u32(q.y) * u32(k.size.x) + u32(q.x)];
}
fn height(c: vec2i) -> f32 { return 1.0 - exp(-at(c).x * k.gain); }

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = vec2i(pos.xy);
  let raw = at(c);
  let h = 1.0 - exp(-raw.x * k.gain);
  let old = 1.0 - exp(-raw.y * k.gain * 1.4);

  // Treat the trail as a wet surface: thicker trail stands higher.
  let slope = vec2f(
    height(c + vec2i(-1, 0)) - height(c + vec2i(1, 0)),
    height(c + vec2i(0, -1)) - height(c + vec2i(0, 1)));
  let n = normalize(vec3f(slope * k.relief, 1.0));
  let reach = min(k.size.x, k.size.y);
  let l = normalize(vec3f((k.light - pos.xy) / reach, 0.45));
  let diffuse = max(dot(n, l), 0.0);
  let shine = pow(max(dot(n, normalize(l + vec3f(0.0, 0.0, 1.0))), 0.0), 48.0);
  let near = exp(-dot(k.light - pos.xy, k.light - pos.xy) / (reach * reach * 0.35));

  var body = mix(k.colors[1].rgb * old, k.colors[2].rgb, smoothstep(0.05, 0.4, h));
  body = mix(body, k.colors[3].rgb, smoothstep(0.3, 0.75, h));
  body = mix(body, k.colors[4].rgb, smoothstep(0.8, 1.05, h));
  var color = k.colors[0].rgb + body * (0.45 + 0.65 * diffuse) * (0.8 + 0.4 * near);
  color += k.colors[4].rgb * shine * h * (0.08 + 0.5 * near);

  let grain = fract(sin(dot(pos.xy, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  return vec4f(color + grain / 200.0, 1.0);
}
