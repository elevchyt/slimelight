import { agentsFrag, displayFrag, quadVert, trailFrag, visitsFrag, visitsVert } from '../shaders/webgl'
import type { Engine, Look, SimState, StepParams } from './types'

const AGENT_COLUMNS = 1024

interface Target {
  texture: WebGLTexture
  framebuffer: WebGLFramebuffer
}

/** The same simulation on WebGL2: textures hold the state, fragment shaders update it. */
export function createWebGL(canvas: HTMLCanvasElement): Engine | null {
  const gl = canvas.getContext('webgl2', {
    alpha: false, antialias: false, depth: false, powerPreference: 'high-performance',
  })
  if (!gl || !gl.getExtension('EXT_color_buffer_float')) return null

  function program(vertex: string, fragment: string) {
    const handle = gl!.createProgram()
    for (const [type, source] of [[gl!.VERTEX_SHADER, vertex], [gl!.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl!.createShader(type)!
      gl!.shaderSource(shader, source)
      gl!.compileShader(shader)
      gl!.attachShader(handle, shader)
    }
    gl!.linkProgram(handle)
    if (!gl!.getProgramParameter(handle, gl!.LINK_STATUS) && !gl!.isContextLost()) {
      const logs = gl!.getAttachedShaders(handle)?.map((s) => gl!.getShaderInfoLog(s)).join('\n')
      throw new Error(`Shader failed: ${gl!.getProgramInfoLog(handle)}\n${logs}`)
    }
    const known = new Map<string, WebGLUniformLocation | null>()
    return {
      handle,
      at(name: string) {
        if (!known.has(name)) known.set(name, gl!.getUniformLocation(handle, name))
        return known.get(name)!
      },
    }
  }
  const agentsProgram = program(quadVert, agentsFrag)
  const visitsProgram = program(visitsVert, visitsFrag)
  const trailProgram = program(quadVert, trailFrag)
  const displayProgram = program(quadVert, displayFrag)
  gl.bindVertexArray(gl.createVertexArray())
  gl.blendFunc(gl.ONE, gl.ONE)

  let width = 0
  let height = 0
  let count = 0
  let frame = 0
  let agents: Target[] = []
  let trails: Target[] = []
  let visits: Target | undefined

  function target(internal: number, w: number, h: number): Target {
    const texture = gl!.createTexture()
    gl!.bindTexture(gl!.TEXTURE_2D, texture)
    gl!.texStorage2D(gl!.TEXTURE_2D, 1, internal, w, h)
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.NEAREST)
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.NEAREST)
    const framebuffer = gl!.createFramebuffer()
    gl!.bindFramebuffer(gl!.FRAMEBUFFER, framebuffer)
    gl!.framebufferTexture2D(gl!.FRAMEBUFFER, gl!.COLOR_ATTACHMENT0, gl!.TEXTURE_2D, texture, 0)
    return { texture, framebuffer }
  }

  function allocate(state: SimState) {
    for (const old of [...agents, ...trails, visits]) {
      if (!old) continue
      gl!.deleteTexture(old.texture)
      gl!.deleteFramebuffer(old.framebuffer)
    }
    width = state.width
    height = state.height
    count = state.agents.length / 4
    const rows = count / AGENT_COLUMNS
    agents = [target(gl!.RGBA32F, AGENT_COLUMNS, rows), target(gl!.RGBA32F, AGENT_COLUMNS, rows)]
    trails = [target(gl!.RG16F, width, height), target(gl!.RG16F, width, height)]
    visits = target(gl!.R16F, width, height)
    canvas.width = width
    canvas.height = height
  }

  function bind(unit: number, { texture }: Target) {
    gl!.activeTexture(gl!.TEXTURE0 + unit)
    gl!.bindTexture(gl!.TEXTURE_2D, texture)
  }

  function uploadTrail(trail: Float32Array) {
    bind(0, trails[0])
    gl!.texSubImage2D(gl!.TEXTURE_2D, 0, 0, 0, width, height, gl!.RG, gl!.FLOAT, trail)
  }

  return {
    api: 'WebGL2',
    vendor: '',

    write(state) {
      if (state.width !== width || state.height !== height || state.agents.length / 4 !== count) allocate(state)
      bind(0, agents[0])
      gl.texSubImage2D(
        gl.TEXTURE_2D, 0, 0, 0, AGENT_COLUMNS, count / AGENT_COLUMNS, gl.RGBA, gl.FLOAT, state.agents,
      )
      uploadTrail(state.trail)
    },

    async read() {
      const agentData = new Float32Array(count * 4)
      gl.bindFramebuffer(gl.FRAMEBUFFER, agents[0].framebuffer)
      gl.readPixels(0, 0, AGENT_COLUMNS, count / AGENT_COLUMNS, gl.RGBA, gl.FLOAT, agentData)
      const rgba = new Float32Array(width * height * 4)
      gl.bindFramebuffer(gl.FRAMEBUFFER, trails[0].framebuffer)
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, rgba)
      const trail = new Float32Array(width * height * 2)
      for (let i = 0; i < width * height; i++) {
        trail[i * 2] = rgba[i * 4]
        trail[i * 2 + 1] = rgba[i * 4 + 1]
      }
      return { width, height, agents: agentData, trail }
    },

    writeTrail: uploadTrail,

    step(s: StepParams) {
      // Move every cell.
      gl.useProgram(agentsProgram.handle)
      gl.bindFramebuffer(gl.FRAMEBUFFER, agents[1].framebuffer)
      gl.viewport(0, 0, AGENT_COLUMNS, count / AGENT_COLUMNS)
      bind(0, agents[0])
      bind(1, trails[0])
      gl.uniform1i(agentsProgram.at('agents'), 0)
      gl.uniform1i(agentsProgram.at('trail'), 1)
      gl.uniform2f(agentsProgram.at('size'), width, height)
      gl.uniform1ui(agentsProgram.at('frame'), frame++)
      gl.uniform1f(agentsProgram.at('sensorAngle'), s.sensorAngle)
      gl.uniform1f(agentsProgram.at('turnAngle'), s.turnAngle)
      gl.uniform1f(agentsProgram.at('sensorDist'), s.sensorDist)
      gl.uniform1f(agentsProgram.at('stepSize'), s.stepSize)
      gl.uniform1f(agentsProgram.at('crowd'), s.crowd)
      gl.uniform1f(agentsProgram.at('spores'), s.spores)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      agents.reverse()

      // Count how many cells landed on each pixel.
      gl.useProgram(visitsProgram.handle)
      gl.bindFramebuffer(gl.FRAMEBUFFER, visits!.framebuffer)
      gl.viewport(0, 0, width, height)
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT)
      bind(0, agents[0])
      gl.uniform1i(visitsProgram.at('agents'), 0)
      gl.uniform2f(visitsProgram.at('size'), width, height)
      gl.enable(gl.BLEND)
      gl.drawArrays(gl.POINTS, 0, count)
      gl.disable(gl.BLEND)

      // Blur and fade the trail, then add the new deposits.
      gl.useProgram(trailProgram.handle)
      gl.bindFramebuffer(gl.FRAMEBUFFER, trails[1].framebuffer)
      bind(0, trails[0])
      bind(1, visits!)
      gl.uniform1i(trailProgram.at('trail'), 0)
      gl.uniform1i(trailProgram.at('visits'), 1)
      gl.uniform2f(trailProgram.at('size'), width, height)
      gl.uniform2f(trailProgram.at('food'), s.foodX, s.foodY)
      gl.uniform1f(trailProgram.at('deposit'), s.deposit)
      gl.uniform1f(trailProgram.at('decay'), s.decay)
      gl.uniform1f(trailProgram.at('foodRadius'), s.foodRadius)
      gl.uniform1f(trailProgram.at('foodAmount'), s.foodAmount)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      trails.reverse()
    },

    draw(look: Look) {
      gl.useProgram(displayProgram.handle)
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      gl.viewport(0, 0, width, height)
      bind(0, trails[0])
      gl.uniform1i(displayProgram.at('trail'), 0)
      gl.uniform2f(displayProgram.at('size'), width, height)
      gl.uniform2f(displayProgram.at('light'), look.lightX, look.lightY)
      gl.uniform1f(displayProgram.at('gain'), look.gain)
      gl.uniform1f(displayProgram.at('relief'), look.relief)
      gl.uniform3fv(displayProgram.at('colors'), look.colors.flat())
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },

    onLost(callback) {
      canvas.addEventListener('webglcontextlost', callback, { once: true })
    },
  }
}
