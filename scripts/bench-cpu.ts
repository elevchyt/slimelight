// Times the page's CPU code: node scripts/bench-cpu.ts
import { cpus } from 'node:os'
import { createCPU } from '../src/sim/cpu.ts'

const width = 1920
const height = 1080
const count = 2 ** 20
const agents = new Float32Array(count * 4)
for (let i = 0; i < agents.length; i += 4) {
  agents.set([Math.random() * width, Math.random() * height, Math.random() * 6.28, Math.random()], i)
}
const cpu = createCPU({ width, height, agents, trail: new Float32Array(width * height * 2) })
const degrees = Math.PI / 180
// The "Veins" preset.
const params = {
  sensorAngle: 18 * degrees, turnAngle: 50 * degrees, sensorDist: 34, stepSize: 2, crowd: 4, spores: 0.002,
  decay: 0.86, deposit: (0.14 * width * height) / count, foodX: 0, foodY: 0, foodRadius: 1, foodAmount: 0,
}
for (let i = 0; i < 60; i++) cpu.step(params) // let a pattern form and the JIT warm up
const started = performance.now()
for (let i = 0; i < 100; i++) cpu.step(params)
const ms = (performance.now() - started) / 100
console.log(`${cpus()[0].model.trim()}, one core: ${ms.toFixed(1)} ms per step, ${(1000 / ms).toFixed(1)} steps a second`)
