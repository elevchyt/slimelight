import type { RGB } from './sim/types'

export interface Preset {
  id: string
  name: string
  /** degrees */
  sensorAngle: number
  turnAngle: number
  sensorDist: number
  stepSize: number
  /** Crowding limit, where 1 is the average trail strength. Higher means thinner, sparser veins. */
  crowd: number
  spores: number
  decay: number
  gain: number
  relief: number
  colors: [RGB, RGB, RGB, RGB, RGB]
}

const hex = (value: string): RGB => {
  const n = parseInt(value.slice(1), 16)
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]
}
const colors = (...list: [string, string, string, string, string]) => list.map(hex) as Preset['colors']

export const presets: Preset[] = [
  {
    id: 'veins', name: 'Veins',
    sensorAngle: 18, turnAngle: 50, sensorDist: 34, stepSize: 2,
    crowd: 4, spores: 0.002, decay: 0.86, gain: 0.45, relief: 4,
    colors: colors('#07080b', '#4a1f3d', '#a3420f', '#f2b705', '#fff0a6'),
  },
  {
    id: 'coral', name: 'Coral',
    sensorAngle: 110, turnAngle: 25, sensorDist: 18, stepSize: 1.5,
    crowd: 2, spores: 0.0005, decay: 0.9, gain: 0.5, relief: 5,
    colors: colors('#08070c', '#232a6b', '#a01c58', '#ff6f59', '#ffd9b8'),
  },
  {
    id: 'lace', name: 'Lace',
    sensorAngle: 45, turnAngle: 20, sensorDist: 14, stepSize: 1.2,
    crowd: 3, spores: 0.001, decay: 0.92, gain: 0.5, relief: 4,
    colors: colors('#05090c', '#123c63', '#12708f', '#62d9d9', '#e6fff8'),
  },
  {
    id: 'leaf', name: 'Leaf',
    sensorAngle: 22, turnAngle: 45, sensorDist: 9, stepSize: 1,
    crowd: 2, spores: 0.0004, decay: 0.9, gain: 0.55, relief: 5,
    colors: colors('#060a08', '#134238', '#2a6e34', '#9fd348', '#f3ffc4'),
  },
]
