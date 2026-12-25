import '@fontsource-variable/instrument-sans'
import '@fontsource-variable/unbounded'
import './style.css'
import { gpuName } from './gpu-name'
import { presets, type Preset } from './presets'
import { seedWord, withCount, withSize } from './seed'
import type { FromWorker, ToWorker } from './sim/cpu.worker'
import type { Engine, Look, RGB, SimState, StepParams } from './sim/types'
import { createWebGL } from './sim/webgl'
import { createWebGPU } from './sim/webgpu'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const canvas = $<HTMLCanvasElement>('stage')

const STEPS_PER_SECOND = 60
const MIN_COUNT = 2 ** 16
const MAX_COUNT = 2 ** 22
const WORD_HOLD = 1200 // ms the word stays readable
const BURST = 1100 // ms the cells then fly apart, before they start to smell each other

const smallScreen = matchMedia('(max-width: 720px), (pointer: coarse)').matches
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches

let engine: Engine
let chip = 'GPU'
let count = smallScreen ? 2 ** 18 : 2 ** 20
let pixelBudget = smallScreen ? 1.0e6 : 2.2e6
let width = 0
let height = 0
let preset = presets[0]
let paused = false
let busy = false // true while the state is moving between engines
let autoTune = true
let born = 0
let worker: Worker | null = null

const pointer = { x: 0, y: 0, down: false, seen: false, strength: 0 }
const light = { x: 0, y: 0 }

// Settings glide towards the chosen preset, so patterns melt into each other.
const now = structuredClone(preset)
function glide(amount: number) {
  const mix = (a: number, b: number) => a + (b - a) * amount
  for (const key of ['sensorAngle', 'turnAngle', 'sensorDist', 'stepSize', 'crowd', 'spores', 'decay', 'gain', 'relief'] as const) {
    now[key] = mix(now[key], preset[key])
  }
  now.colors = now.colors.map((c, i) => c.map((v, j) => mix(v, preset.colors[i][j])) as RGB) as Preset['colors']
}

function params(time: number): StepParams {
  const age = time - born
  const flight = Math.min(Math.max((age - WORD_HOLD) / BURST, 0), 1)
  const settled = flight === 1
  const degrees = Math.PI / 180
  return {
    sensorAngle: now.sensorAngle * degrees,
    turnAngle: settled ? now.turnAngle * degrees : 0,
    sensorDist: now.sensorDist,
    // The burst starts gently, peaks halfway and carries cells across most of the screen.
    stepSize: settled ? now.stepSize : Math.sin(flight * Math.PI) ** 2 * Math.max(width, height) * 0.013,
    crowd: now.crowd,
    spores: age < WORD_HOLD ? 0 : now.spores,
    // Keeps the average trail strength at 1, whatever the cell count is.
    deposit: ((1 - now.decay) * width * height) / count,
    decay: now.decay,
    foodX: pointer.x,
    foodY: pointer.y,
    foodRadius: Math.min(width, height) * 0.09,
    // Enough to smell perfect, but not so much that it counts as crowded.
    foodAmount: pointer.strength * now.crowd * (1 - now.decay),
  }
}

function look(time: number): Look {
  const drift = time / 9000
  const targetX = pointer.seen ? pointer.x : width * (0.5 + 0.36 * Math.cos(drift))
  const targetY = pointer.seen ? pointer.y : height * (0.42 + 0.3 * Math.sin(drift * 1.3))
  light.x += (targetX - light.x) * 0.06
  light.y += (targetY - light.y) * 0.06
  return { lightX: light.x, lightY: light.y, gain: now.gain, relief: now.relief, colors: now.colors }
}

function simSize() {
  const w = canvas.clientWidth
  const h = canvas.clientHeight
  const scale = Math.min(Math.min(devicePixelRatio, 2), Math.sqrt(pixelBudget / (w * h)))
  return { w: Math.max(Math.round(w * scale), 64), h: Math.max(Math.round(h * scale), 64) }
}

async function begin() {
  const { w, h } = simSize()
  const state = await seedWord(w, h, count, "'Unbounded Variable'")
  install(state)
  light.x = w * 0.2
  light.y = h * 0.3
  born = performance.now()
}

function install(state: SimState) {
  width = state.width
  height = state.height
  count = state.agents.length / 4
  engine.write(state)
  showCount()
}

/** Takes the live state out of the running engine, changes it, and puts it back. */
async function change(edit: (state: SimState) => SimState) {
  if (busy) return
  busy = true
  const onCpu = worker !== null
  try {
    const state = onCpu ? await stopWorker() : await engine.read()
    install(edit(state))
    if (onCpu) await startWorker()
  } finally {
    busy = false
    resetMeter()
  }
}

// ---------- CPU mode ----------

const tell = (message: ToWorker, transfer: Transferable[] = []) => worker?.postMessage(message, transfer)

async function startWorker() {
  const state = await engine.read()
  worker = new Worker(new URL('./sim/cpu.worker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
    if (data.type !== 'frame') return
    if (!busy) engine.writeTrail(data.trail)
    meter.steps += data.steps
    tell({ type: 'recycle', trail: data.trail }, [data.trail.buffer])
  }
  tell({ type: 'start', state, params: params(performance.now()) }, [state.agents.buffer, state.trail.buffer])
}

function stopWorker(): Promise<SimState> {
  const running = worker!
  return new Promise((resolve) => {
    running.addEventListener('message', ({ data }: MessageEvent<FromWorker>) => {
      if (data.type !== 'stopped') return
      running.terminate()
      worker = null
      resolve(data.state)
    })
    tell({ type: 'stop' })
  })
}

async function runOn(target: 'gpu' | 'cpu') {
  if (busy || (target === 'cpu') === (worker !== null)) return
  autoTune = false
  busy = true
  if (target === 'cpu') {
    gpuRate = meter.rate || gpuRate
    setPaused(false)
  }
  for (const button of $('processor').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.on === target))
  }
  $('chip').textContent = target === 'cpu' ? 'CPU' : chip
  document.body.classList.toggle('on-cpu', target === 'cpu')
  try {
    if (target === 'cpu') await startWorker()
    else engine.write(await stopWorker())
  } finally {
    busy = false
    resetMeter()
  }
}

// ---------- Speed readout ----------

const meter = { steps: 0, frames: 0, since: 0, rate: 0 }
let gpuRate = STEPS_PER_SECOND
let slowReadings = 0

function resetMeter() {
  Object.assign(meter, { steps: 0, frames: 0, since: performance.now(), rate: 0 })
  $('rate').textContent = worker ? 'Measuring…' : '\u00a0'
}

function updateMeter(time: number) {
  const seconds = (time - meter.since) / 1000
  if (seconds < (worker ? 1.5 : 1)) return
  if (seconds > 4) return resetMeter() // the tab was in the background
  meter.rate = meter.steps / seconds
  const fps = meter.frames / seconds
  const shown = meter.rate < 9.5 ? meter.rate.toFixed(1) : String(Math.round(meter.rate))
  let text = `${shown} steps a second`
  if (worker && meter.rate > 0) {
    const slower = gpuRate / meter.rate
    text += `, one core${slower > 1.3 ? `. Your GPU did ${Math.round(gpuRate)}.` : ''}`
  } else {
    text += ` with ${engine.api}`
  }
  if (!paused) $('rate').textContent = text
  Object.assign(meter, { steps: 0, frames: 0, since: time })

  // Too slow for this device? Quietly use fewer cells, then fewer pixels.
  // One slow reading can be a hiccup, so wait for two in a row.
  const slow = autoTune && !worker && !paused && time - born > 2500 && (meter.rate < 45 || fps < 24)
  slowReadings = slow ? slowReadings + 1 : 0
  if (slowReadings === 2) {
    slowReadings = 0
    if (count > (smallScreen ? 2 ** 17 : 2 ** 18)) void change((s) => withCount(s, count / 2))
    else if (pixelBudget > 5e5) {
      pixelBudget *= 0.6
      void change(fit)
    }
  }
}

const fit = (state: SimState) => {
  const { w, h } = simSize()
  return withSize(state, w, h)
}

// ---------- Main loop ----------

let last = 0
let owed = 0

function tick(time: number) {
  requestAnimationFrame(tick)
  const elapsed = Math.min(time - last, 100)
  last = time
  if (busy || !width) return
  meter.frames++
  pointer.strength += ((pointer.down ? 1 : 0) - pointer.strength) * 0.15

  if (!paused) {
    // Always 60 steps a second, whatever the screen's refresh rate is.
    owed = Math.min(owed + (elapsed * STEPS_PER_SECOND) / 1000, 3)
    if (worker) {
      owed = 0
      glide(0.05)
      tell({ type: 'params', params: params(time) })
    }
    for (; owed >= 0.9; owed--) {
      glide(0.05)
      engine.step(params(time))
      meter.steps++
    }
  }
  engine.draw(look(time))
  updateMeter(time)
}

// ---------- Page ----------

function showCount() {
  $('count').textContent = count.toLocaleString('en-US')
  $<HTMLButtonElement>('fewer').disabled = count <= MIN_COUNT
  $<HTMLButtonElement>('more').disabled = count >= MAX_COUNT
}

function setPaused(value: boolean) {
  if (value && worker) return void runOn('gpu').then(() => setPaused(true))
  paused = value
  $('pause').classList.toggle('paused', value)
  $('pause').setAttribute('aria-label', value ? 'Play' : 'Pause')
  if (value) $('rate').textContent = 'Paused'
  else resetMeter()
}

function choose(next: Preset) {
  preset = next
  const css = (c: RGB) => `rgb(${c.map((v) => Math.round(v * 255)).join(' ')})`
  document.documentElement.style.setProperty('--accent', css(next.colors[3]))
  document.documentElement.style.setProperty('--accent-pale', css(next.colors[4]))
  for (const button of $('looks').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.id === next.id))
  }
}

function buildLooks() {
  for (const p of presets) {
    const button = document.createElement('button')
    const [, , deep, mid, pale] = p.colors.map((c) => `rgb(${c.map((v) => v * 255).join(' ')})`)
    button.dataset.id = p.id
    button.style.setProperty('--swatch', `radial-gradient(circle at 35% 30%, ${pale}, ${mid} 45%, ${deep})`)
    button.textContent = p.name
    button.onclick = () => choose(p)
    $('looks').append(button)
  }
}

function wireUp() {
  const move = (event: PointerEvent) => {
    pointer.x = (event.clientX / canvas.clientWidth) * width
    pointer.y = (event.clientY / canvas.clientHeight) * height
    pointer.seen = event.pointerType === 'mouse' || pointer.down
  }
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId)
    pointer.down = true
    move(event)
    $('hint').classList.add('gone')
  })
  canvas.addEventListener('pointermove', move)
  for (const name of ['pointerup', 'pointercancel'] as const) {
    canvas.addEventListener(name, (event) => {
      pointer.down = false
      if (event.pointerType !== 'mouse') pointer.seen = false
    })
  }
  document.documentElement.addEventListener('pointerleave', () => (pointer.seen = false))

  const resizeCount = (factor: number) => {
    const next = Math.min(Math.max(count * factor, MIN_COUNT), MAX_COUNT)
    autoTune = false
    if (next !== count) void change((state) => withCount(state, next))
  }
  $('fewer').onclick = () => resizeCount(0.5)
  $('more').onclick = () => resizeCount(2)
  $('pause').onclick = () => setPaused(!paused)
  $('restart').onclick = async () => {
    await runOn('gpu')
    setPaused(false)
    await begin()
  }
  for (const button of $('processor').querySelectorAll('button')) {
    button.onclick = () => void runOn(button.dataset.on as 'gpu' | 'cpu')
  }

  const about = $<HTMLDialogElement>('about')
  $('open-about').onclick = () => about.showModal()
  $('close-about').onclick = () => about.close()
  about.onclick = (event) => event.target === about && about.close()
  $('try-cpu').onclick = () => {
    about.close()
    void runOn('cpu')
  }

  addEventListener('keydown', (event) => {
    if (event.code !== 'Space' || about.open || event.target instanceof HTMLButtonElement) return
    event.preventDefault()
    setPaused(!paused)
  })

  let timer = 0
  new ResizeObserver(() => {
    clearTimeout(timer)
    timer = window.setTimeout(() => {
      const { w, h } = simSize()
      if (width && (w !== width || h !== height)) void change(fit)
    }, 200)
  }).observe(canvas)
  document.addEventListener('visibilitychange', resetMeter)
}

function fail(title: string, text: string, reload = false) {
  $('fallback-title').textContent = title
  $('fallback-text').textContent = text
  $('reload').hidden = !reload
  $('reload').onclick = () => location.reload()
  $('fallback').hidden = false
  $('dock').hidden = true
  $('hint').hidden = true
}

async function start() {
  buildLooks()
  choose(preset)
  wireUp()

  // ?gpu=webgl skips WebGPU, which is handy for comparing the two.
  const wanted = new URLSearchParams(location.search).get('gpu')
  const webgpu = wanted === 'webgl' ? null : await createWebGPU(canvas).catch(() => null)
  const found = webgpu ?? createWebGL(canvas)
  if (!found) {
    fail('No graphics card to grow on', 'Slimelight needs WebGPU or WebGL2. Try a recent Chrome, Edge, Safari or Firefox with hardware acceleration turned on.')
    return
  }
  engine = found
  engine.onLost(() => {
    fail('The GPU stopped responding', 'Your browser closed the connection to the graphics card.', true)
  })
  chip = gpuName(engine.vendor)
  $('chip').textContent = chip
  $('api').textContent = engine.api

  await begin()
  $('dock').hidden = false
  document.body.classList.add('ready')
  resetMeter()

  if (calm) {
    // Reduced motion: grow the pattern out of sight, then show it standing still.
    born = -1e6
    for (let i = 0; i < 400; i++) engine.step(params(performance.now()))
    setPaused(true)
  }
  setTimeout(() => $('hint').classList.add('gone'), 12000)
  requestAnimationFrame((time) => {
    last = time
    tick(time)
  })
}

if (import.meta.env.DEV) {
  // For tuning presets from the console: skip ahead with any settings.
  Object.assign(window, {
    grow(settings: Partial<Preset>, steps: number) {
      Object.assign(now, settings)
      Object.assign(preset, settings)
      for (let i = 0; i < steps; i++) engine.step(params(performance.now()))
      engine.draw(look(performance.now()))
    },
  })
}

void start()
