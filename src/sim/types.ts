/** One full simulation state, as plain arrays, so it can move between engines. */
export interface SimState {
  width: number
  height: number
  /** x, y, heading, random seed: four floats per cell. */
  agents: Float32Array
  /** fresh trail, old trail: two floats per pixel. */
  trail: Float32Array
}

/** Everything one simulation step needs to know. Distances are in simulation pixels. */
export interface StepParams {
  sensorAngle: number
  turnAngle: number
  sensorDist: number
  stepSize: number
  /** Trail strength at which a spot smells best. Beyond it, cells turn away. */
  crowd: number
  /** Chance per step that a cell restarts at a random spot. */
  spores: number
  deposit: number
  decay: number
  foodX: number
  foodY: number
  foodRadius: number
  foodAmount: number
}

export type RGB = [number, number, number]

export interface Look {
  lightX: number
  lightY: number
  gain: number
  relief: number
  /** background, old trail, then thin to thick fresh trail */
  colors: [RGB, RGB, RGB, RGB, RGB]
}

export interface Engine {
  readonly api: 'WebGPU' | 'WebGL2'
  readonly vendor: string
  /** Replaces the whole state, resizing buffers when needed. */
  write(state: SimState): void
  read(): Promise<SimState>
  /** Replaces only the trail. Used to display what the CPU computed. */
  writeTrail(trail: Float32Array): void
  step(params: StepParams): void
  draw(look: Look): void
  onLost(callback: () => void): void
}
