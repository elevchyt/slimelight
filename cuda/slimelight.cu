// Slimelight in CUDA C++. The same three rules as the web page, as three kernels:
//   move_cells    one thread per cell
//   update_trail  one thread per pixel
//   draw          one thread per pixel, only when a picture is wanted

struct Cell { float x, y, heading, seed; };

struct Params {
  int width, height, count, frame;
  float sensor_angle, turn_angle, sensor_dist, step_size;
  float crowd, spores, deposit, decay;
};

__device__ float random01(unsigned seed) {
  unsigned s = seed * 747796405u + 2891336453u;
  unsigned w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
  return ((w >> 22) ^ w) / 4294967296.0f;
}

__device__ float wrap(float v, float size) { return v - floorf(v / size) * size; }

__device__ int pixel(const Params &p, float x, float y) {
  int cx = min((int)wrap(x, p.width), p.width - 1);
  int cy = min((int)wrap(y, p.height), p.height - 1);
  return cy * p.width + cx;
}

// More trail smells better, until it gets crowded. Past that point it repels.
__device__ float smell(const Params &p, const float2 *trail, const Cell &c, float turn) {
  float s, co;
  sincosf(c.heading + turn, &s, &co);
  float v = trail[pixel(p, c.x + co * p.sensor_dist, c.y + s * p.sensor_dist)].x;
  return v * (2.0f * p.crowd - v);
}

extern "C" __global__ void move_cells(Params p, Cell *cells, const float2 *trail, unsigned *visits) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= p.count) return;
  Cell c = cells[id];
  float dice = random01((unsigned)id ^ (p.frame * 1664525u));

  // 1. Smell the trail ahead, to the left and to the right.
  float ahead = smell(p, trail, c, 0.0f);
  float left  = smell(p, trail, c, -p.sensor_angle);
  float right = smell(p, trail, c, +p.sensor_angle);

  // 2. Turn towards the strongest smell. Pick a side at random on a tie.
  if (ahead < left && ahead < right) c.heading += dice < 0.5f ? p.turn_angle : -p.turn_angle;
  else if (left > ahead && left > right) c.heading -= p.turn_angle;
  else if (right > ahead && right > left) c.heading += p.turn_angle;
  c.heading = fmodf(c.heading, 6.2831853f);

  // 3. Step forward and leave a trail.
  float s, co, speed = p.step_size * (0.7f + 0.6f * c.seed);
  sincosf(c.heading, &s, &co);
  c.x = wrap(c.x + co * speed, p.width);
  c.y = wrap(c.y + s * speed, p.height);

  // Now and then a cell dies, and a spore lands somewhere else in its place.
  if (dice > 1.0f - p.spores) {
    c.x = random01(id + p.frame * 7919u) * p.width * 0.9999f;
    c.y = random01(id * 31u + p.frame) * p.height * 0.9999f;
  }
  cells[id] = c;
  atomicAdd(&visits[pixel(p, c.x, c.y)], 1u);
}

// Blur, fade, then add what the cells just dropped.
extern "C" __global__ void update_trail(Params p, const float2 *before, float2 *after, unsigned *visits) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.width || y >= p.height) return;

  float fresh = 0, old = 0;
  for (int j = -1; j <= 1; j++) {
    int row = (y + j + p.height) % p.height * p.width;
    for (int i = -1; i <= 1; i++) {
      float2 v = before[row + (x + i + p.width) % p.width];
      fresh += v.x;
      old += v.y;
    }
  }
  int here = y * p.width + x;
  fresh = fresh / 9 * p.decay + visits[here] * p.deposit;
  visits[here] = 0;
  after[here] = make_float2(fresh, old / 9 * 0.985f + fresh * 0.015f);
}

__device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ float3 operator*(float3 a, float k) { return make_float3(a.x * k, a.y * k, a.z * k); }
__device__ float3 blend(float3 a, float3 b, float from, float to, float v) {
  float t = fminf(fmaxf((v - from) / (to - from), 0.0f), 1.0f);
  t = t * t * (3 - 2 * t);
  return a * (1 - t) + b * t;
}

// Lights the trail like a wet surface: thicker trail stands higher.
extern "C" __global__ void draw(Params p, const float2 *trail, uchar4 *image, const float3 *colors, float gain, float relief) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.width || y >= p.height) return;

  auto height = [&](int i, int j) {
    i = min(max(i, 0), p.width - 1);
    j = min(max(j, 0), p.height - 1);
    return 1 - expf(-trail[j * p.width + i].x * gain);
  };
  float h = height(x, y);
  float old = 1 - expf(-trail[y * p.width + x].y * gain * 1.4f);
  float nx = (height(x - 1, y) - height(x + 1, y)) * relief;
  float ny = (height(x, y - 1) - height(x, y + 1)) * relief;
  float n = rsqrtf(nx * nx + ny * ny + 1);

  float reach = min(p.width, p.height);
  float lx = (p.width * 0.68f - x) / reach, ly = (p.height * 0.32f - y) / reach, lz = 0.45f;
  float near = expf(-(lx * lx + ly * ly) / 0.35f);
  float l = rsqrtf(lx * lx + ly * ly + lz * lz);
  lx *= l; ly *= l; lz *= l;
  float diffuse = fmaxf((nx * lx + ny * ly + lz) * n, 0.0f);
  float half_z = lz + 1, hl = rsqrtf(lx * lx + ly * ly + half_z * half_z);
  float shine = powf(fmaxf((nx * lx + ny * ly + half_z) * n * hl, 0.0f), 48);

  float3 body = blend(colors[1] * old, colors[2], 0.05f, 0.4f, h);
  body = blend(body, colors[3], 0.3f, 0.75f, h);
  body = blend(body, colors[4], 0.8f, 1.05f, h);
  float3 c = colors[0] + body * ((0.45f + 0.65f * diffuse) * (0.8f + 0.4f * near))
           + colors[4] * (shine * h * (0.08f + 0.5f * near));
  auto byte = [](float v) { return (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255 + 0.5f); };
  image[y * p.width + x] = make_uchar4(byte(c.x), byte(c.y), byte(c.z), 255);
}
