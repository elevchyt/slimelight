import type { SimState, StepParams } from './types'

const TAU = Math.PI * 2

/**
 * The same simulation as ordinary code: one loop over the cells, one over the pixels.
 * It takes shortcuts the GPU version doesn't need, to give the CPU a fair chance.
 */
export function createCPU(state: SimState) {
  let next = new Float32Array(state.trail.length)
  const visits = new Float32Array(state.width * state.height)

  function step(params: StepParams) {
    const { width, height, agents, trail } = state
    const { sensorDist, turnAngle, stepSize, crowd, spores, deposit, decay } = params
    // Turning a direction by a fixed angle needs these once, not a sine per cell.
    const cosS = Math.cos(params.sensorAngle)
    const sinS = Math.sin(params.sensorAngle)

    // Positions are never more than one screen outside, so wrapping needs no division.
    const smell = (x: number, y: number) => {
      if (x < 0) x += width
      else if (x >= width) x -= width
      if (y < 0) y += height
      else if (y >= height) y -= height
      const v = trail[((y | 0) * width + (x | 0)) * 2]
      return v * (2 * crowd - v)
    }

    for (let i = 0; i < agents.length; i += 4) {
      let x = agents[i]
      let y = agents[i + 1]
      let angle = agents[i + 2]
      const dx = Math.cos(angle) * sensorDist
      const dy = Math.sin(angle) * sensorDist
      const ahead = smell(x + dx, y + dy)
      const left = smell(x + dx * cosS + dy * sinS, y + dy * cosS - dx * sinS)
      const right = smell(x + dx * cosS - dy * sinS, y + dy * cosS + dx * sinS)
      const dice = Math.random()
      if (ahead < left && ahead < right) angle += dice < 0.5 ? turnAngle : -turnAngle
      else if (left > ahead && left > right) angle -= turnAngle
      else if (right > ahead && right > left) angle += turnAngle
      if (angle > TAU) angle -= TAU
      else if (angle < -TAU) angle += TAU

      const speed = stepSize * (0.7 + 0.6 * agents[i + 3])
      x += Math.cos(angle) * speed
      y += Math.sin(angle) * speed
      if (x < 0) x += width
      else if (x >= width) x -= width
      if (y < 0) y += height
      else if (y >= height) y -= height
      if (dice > 1 - spores) {
        x = Math.random() * width * 0.9999
        y = Math.random() * height * 0.9999
      }
      agents[i] = x
      agents[i + 1] = y
      agents[i + 2] = angle
      visits[(y | 0) * width + (x | 0)]++
    }

    const { foodX, foodY, foodRadius, foodAmount } = params
    const keep = decay / 9
    for (let y = 0; y < height; y++) {
      const up = (y === 0 ? height - 1 : y - 1) * width * 2
      const mid = y * width * 2
      const down = (y === height - 1 ? 0 : y + 1) * width * 2
      const end = (width - 1) * 2
      // Each 3x3 blur reuses the two columns it shares with its neighbour.
      let a0 = trail[up + end] + trail[mid + end] + trail[down + end]
      let a1 = trail[up + end + 1] + trail[mid + end + 1] + trail[down + end + 1]
      let b0 = trail[up] + trail[mid] + trail[down]
      let b1 = trail[up + 1] + trail[mid + 1] + trail[down + 1]
      for (let x = 0; x < width; x++) {
        const r = x === width - 1 ? 0 : x * 2 + 2
        const c0 = trail[up + r] + trail[mid + r] + trail[down + r]
        const c1 = trail[up + r + 1] + trail[mid + r + 1] + trail[down + r + 1]
        const here = y * width + x
        let fresh = (a0 + b0 + c0) * keep + visits[here] * deposit
        if (foodAmount > 0.001) {
          const d = ((x - foodX) ** 2 + (y - foodY) ** 2) / (foodRadius * foodRadius)
          if (d < 4) fresh += foodAmount * Math.exp(-d * 4)
        }
        next[here * 2] = fresh
        next[here * 2 + 1] = ((a1 + b1 + c1) / 9) * 0.985 + fresh * 0.015
        a0 = b0
        a1 = b1
        b0 = c0
        b1 = c1
      }
    }
    visits.fill(0)
    state.trail = next
    next = trail as Float32Array<ArrayBuffer>
  }

  return { state, step }
}
