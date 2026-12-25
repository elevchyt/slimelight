import { createCPU } from './cpu'
import type { SimState, StepParams } from './types'

/**
 * Runs the simulation on a single CPU core, so the page can show what the GPU saves.
 */
export type ToWorker =
  | { type: 'start'; state: SimState; params: StepParams }
  | { type: 'params'; params: StepParams }
  | { type: 'recycle'; trail: Float32Array }
  | { type: 'stop' }
export type FromWorker = { type: 'frame'; trail: Float32Array; steps: number } | { type: 'stopped'; state: SimState }

const post = (message: FromWorker, transfer: Transferable[]) =>
  (self as unknown as Worker).postMessage(message, transfer)

let cpu: ReturnType<typeof createCPU>
let params: StepParams
let spare: Float32Array | null
let running = false
let unreported = 0

// A message to ourselves runs sooner than setTimeout, and still lets other messages in.
const loop = new MessageChannel()
loop.port1.onmessage = () => {
  if (!running) return
  const started = performance.now()
  cpu.step(params)
  unreported++
  if (spare) {
    spare.set(cpu.state.trail)
    post({ type: 'frame', trail: spare, steps: unreported }, [spare.buffer])
    spare = null
    unreported = 0
  }
  // Same speed limit as the GPU: 60 steps a second.
  const early = 1000 / 60 - (performance.now() - started)
  if (early > 1) setTimeout(() => loop.port2.postMessage(0), early)
  else loop.port2.postMessage(0)
}

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  if (data.type === 'start') {
    cpu = createCPU(data.state)
    params = data.params
    spare = new Float32Array(data.state.trail.length)
    running = true
    loop.port2.postMessage(0)
  } else if (data.type === 'params') {
    params = data.params
  } else if (data.type === 'recycle') {
    spare = data.trail
  } else {
    running = false
    const { state } = cpu
    post({ type: 'stopped', state }, [state.agents.buffer, state.trail.buffer])
  }
}
