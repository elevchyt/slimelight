import agentsCode from '../shaders/agents.wgsl?raw'
import displayCode from '../shaders/display.wgsl?raw'
import trailCode from '../shaders/trail.wgsl?raw'
import type { Engine, Look, SimState, StepParams } from './types'

/** Returns null when this browser or machine can't run WebGPU on a real GPU. */
export async function createWebGPU(canvas: HTMLCanvasElement): Promise<Engine | null> {
  if (!navigator.gpu) return null
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter())
  // A software adapter would be slower than WebGL on the real GPU.
  if (!adapter || adapter.info.isFallbackAdapter || adapter.info.architecture === 'swiftshader') return null
  const device = await adapter.requestDevice()

  const compute = (code: string) =>
    device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    })
  const format = navigator.gpu.getPreferredCanvasFormat()
  const display = device.createShaderModule({ code: displayCode })
  const [agentsPipe, trailPipe, displayPipe] = await Promise.all([
    compute(agentsCode),
    compute(trailCode),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: display, entryPoint: 'vs' },
      fragment: { module: display, entryPoint: 'fs', targets: [{ format }] },
    }),
  ])

  // Claim the canvas last, so a failure above leaves it free for WebGL.
  const context = canvas.getContext('webgpu')
  if (!context) return null
  context.configure({ device, format, alphaMode: 'opaque' })

  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage
  const paramsBuffer = device.createBuffer({ size: 64, usage: UNIFORM | COPY_DST })
  const lookBuffer = device.createBuffer({ size: 112, usage: UNIFORM | COPY_DST })

  let width = 0
  let height = 0
  let count = 0
  let frame = 0
  let side = 0 // which of the two trail buffers is current
  let agents: GPUBuffer | undefined
  let visits: GPUBuffer | undefined
  let trails: GPUBuffer[] = []
  let agentGroups: GPUBindGroup[] = []
  let trailGroups: GPUBindGroup[] = []
  let displayGroups: GPUBindGroup[] = []

  const storage = (size: number) => device.createBuffer({ size, usage: STORAGE | COPY_SRC | COPY_DST })
  const group = (pipe: GPUComputePipeline | GPURenderPipeline, buffers: GPUBuffer[]) =>
    device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    })

  function allocate(state: SimState) {
    for (const buffer of [agents, visits, ...trails]) buffer?.destroy()
    width = state.width
    height = state.height
    count = state.agents.length / 4
    side = 0
    const a = (agents = storage(count * 16))
    const v = (visits = storage(width * height * 4))
    trails = [storage(width * height * 8), storage(width * height * 8)]
    canvas.width = width
    canvas.height = height
    const [t0, t1] = trails
    agentGroups = [t0, t1].map((t) => group(agentsPipe, [paramsBuffer, a, t, v]))
    trailGroups = [
      group(trailPipe, [paramsBuffer, t0, t1, v]),
      group(trailPipe, [paramsBuffer, t1, t0, v]),
    ]
    displayGroups = [t0, t1].map((t) => group(displayPipe, [lookBuffer, t]))
  }

  async function download(source: GPUBuffer): Promise<Float32Array> {
    const staging = device.createBuffer({ size: source.size, usage: MAP_READ | COPY_DST })
    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size)
    device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const copy = new Float32Array(staging.getMappedRange().slice(0))
    staging.destroy()
    return copy
  }

  const paramsData = new ArrayBuffer(64)
  const paramsInts = new Uint32Array(paramsData)
  const paramsFloats = new Float32Array(paramsData)
  const lookData = new Float32Array(28)

  return {
    api: 'WebGPU',
    vendor: adapter.info.vendor,

    write(state) {
      if (state.width !== width || state.height !== height || state.agents.length / 4 !== count) allocate(state)
      device.queue.writeBuffer(agents!, 0, state.agents as Float32Array<ArrayBuffer>)
      device.queue.writeBuffer(trails[side], 0, state.trail as Float32Array<ArrayBuffer>)
    },

    async read() {
      const size = { width, height }
      const [agentData, trail] = await Promise.all([download(agents!), download(trails[side])])
      return { ...size, agents: agentData, trail }
    },

    writeTrail(trail) {
      device.queue.writeBuffer(trails[side], 0, trail as Float32Array<ArrayBuffer>)
    },

    step(s: StepParams) {
      paramsInts.set([width, height, count, frame++])
      paramsFloats.set(
        [
          s.sensorAngle, s.turnAngle, s.sensorDist, s.stepSize,
          s.deposit, s.decay, s.foodRadius, s.foodAmount,
          s.foodX, s.foodY, s.crowd, s.spores,
        ],
        4,
      )
      device.queue.writeBuffer(paramsBuffer, 0, paramsData)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(agentsPipe)
      pass.setBindGroup(0, agentGroups[side])
      pass.dispatchWorkgroups(Math.ceil(count / 256))
      pass.setPipeline(trailPipe)
      pass.setBindGroup(0, trailGroups[side])
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16))
      pass.end()
      device.queue.submit([encoder.finish()])
      side = 1 - side
    },

    draw(look: Look) {
      lookData.set([width, height, look.lightX, look.lightY, look.gain, look.relief, 0, 0])
      look.colors.forEach((color, i) => lookData.set(color, 8 + i * 4))
      device.queue.writeBuffer(lookBuffer, 0, lookData)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
      })
      pass.setPipeline(displayPipe)
      pass.setBindGroup(0, displayGroups[side])
      pass.draw(3)
      pass.end()
      device.queue.submit([encoder.finish()])
    },

    onLost(callback) {
      device.lost.then(callback)
    },
  }
}
