import type { SimState } from './sim/types'

const TAU = Math.PI * 2

/** Places every cell inside the letters of a word, facing a random way. */
export async function seedWord(width: number, height: number, count: number, font: string): Promise<SimState> {
  const lines = width > height * 1.1 ? ['slimelight'] : ['slime', 'light']
  await document.fonts.load(`800 100px ${font}`, 'slimelight').catch(() => {})
  const canvas = new OffscreenCanvas(width, height)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.font = `800 100px ${font}`
  const widest = Math.max(...lines.map((line) => ctx.measureText(line).width))
  const size = (Math.min(width * (lines.length > 1 ? 0.78 : 0.7), height * 1.6) / widest) * 100
  ctx.font = `800 ${size}px ${font}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  lines.forEach((line, i) => {
    ctx.fillText(line, width / 2, height * 0.42 + (i - (lines.length - 1) / 2) * size * 0.98)
  })

  const pixels = ctx.getImageData(0, 0, width, height).data
  const inside: number[] = []
  for (let i = 0; i < width * height; i++) if (pixels[i * 4 + 3] > 127) inside.push(i)

  const agents = new Float32Array(count * 4)
  for (let i = 0; i < count; i++) {
    const at = inside.length ? inside[(Math.random() * inside.length) | 0] : (Math.random() * width * height) | 0
    agents.set([(at % width) + Math.random(), ((at / width) | 0) + Math.random(), Math.random() * TAU, Math.random()], i * 4)
  }
  return { width, height, agents, trail: new Float32Array(width * height * 2) }
}

/** Keeps the pattern and changes how many cells live in it. */
export function withCount(state: SimState, count: number): SimState {
  const have = state.agents.length / 4
  if (count <= have) return { ...state, agents: state.agents.slice(0, count * 4) }
  const agents = new Float32Array(count * 4)
  agents.set(state.agents)
  for (let i = have; i < count; i++) {
    const parent = (i % have) * 4
    agents.set([state.agents[parent], state.agents[parent + 1], Math.random() * TAU, Math.random()], i * 4)
  }
  return { ...state, agents }
}

/** Fits the pattern to a new canvas size. */
export function withSize(state: SimState, width: number, height: number): SimState {
  const sx = width / state.width
  const sy = height / state.height
  const agents = state.agents.slice()
  for (let i = 0; i < agents.length; i += 4) {
    agents[i] = Math.min(agents[i] * sx, width - 0.01)
    agents[i + 1] = Math.min(agents[i + 1] * sy, height - 0.01)
  }
  const trail = new Float32Array(width * height * 2)
  for (let y = 0; y < height; y++) {
    const from = Math.min((y / sy) | 0, state.height - 1) * state.width
    for (let x = 0; x < width; x++) {
      const source = (from + Math.min((x / sx) | 0, state.width - 1)) * 2
      const at = (y * width + x) * 2
      trail[at] = state.trail[source]
      trail[at + 1] = state.trail[source + 1]
    }
  }
  return { width, height, agents, trail }
}
