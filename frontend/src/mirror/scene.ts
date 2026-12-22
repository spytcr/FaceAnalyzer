import { SmileWave } from './wave.ts'

export const palette = {
  'нейтрально': '#79a69a', 'радость': '#eb8454', 'удивление': '#ad9dc8',
  'грусть': '#7799bd', 'злость': '#ce605a', 'страх': '#c68ba0',
}
export type Expression = keyof typeof palette
type Scores = Record<Expression, number>
type Point = [number, number]
interface Face {
  box: [number, number, number, number]
  points: Point[]
  scores: Scores
}
export interface Scene { width: number; height: number; faces: Face[]; frameIntervalMs?: number }
export interface Mask {
  id: number
  seenAt: number
  x: number
  y: number
  w: number
  h: number
  tilt: number
  turn: number
  scores: Scores
  expression: Expression
  smilingSince: number | null
}

const expressions = Object.keys(palette) as Expression[]
function updateMasks(previous: Mask[], scene: Scene, now: number, nextId: () => number): Mask[] {
  const poses = scene.faces.map(({ box: [l, t, r, b], points, scores }) => {
    const [eyeL, eyeR, nose] = points
    const turn = nose && eyeL && eyeR ? (nose[0] - (eyeL[0] + eyeR[0]) / 2) / Math.max(1, r - l) : 0
    return {
      x: scene.width - (l + r) / 2, y: (t + b) / 2, w: r - l, h: b - t,
      tilt: eyeL && eyeR ? -Math.atan2(eyeR[1] - eyeL[1], eyeR[0] - eyeL[0]) : 0,
      turn: -Math.max(-0.3, Math.min(0.3, turn)), scores,
    }
  })
  // Match recent observations by position, independent of detector ordering.
  const matches = poses.flatMap((pose, index) => previous.map(mask => ({
    index, mask, distance: Math.hypot(pose.x - mask.x, pose.y - mask.y) / Math.max(1, pose.w, mask.w),
  }))).filter(m => m.distance < 0.9).sort((a, b) => a.distance - b.distance)
  const paired = new Map<number, Mask>()
  const used = new Set<number>()
  for (const { index, mask } of matches) {
    if (!paired.has(index) && !used.has(mask.id)) {
      paired.set(index, mask)
      used.add(mask.id)
    }
  }

  return poses.map((pose, index) => {
    const old = paired.get(index)
    const scores = { ...pose.scores }
    if (old) {
      const blend = 1 - Math.exp(-(now - old.seenAt) / 230)
      for (const e of expressions) scores[e] = old.scores[e] + blend * (scores[e] - old.scores[e])
    }
    const expression = expressions.reduce((best, e) => scores[e] > scores[best] ? e : best)
    const smiling = expression === 'радость' && scores['радость'] >= 0.5
    return {
      ...pose, scores, expression, id: old?.id ?? nextId(), seenAt: now,
      smilingSince: smiling ? old?.smilingSince ?? now : null,
    }
  })
}

export class MirrorScene {
  masks: Mask[] = []
  size: [number, number] = [1280, 720]
  last = -Infinity
  wave = new SmileWave()
  private nextId = 0
  private interval = 0

  isStale(now: number) {
    return Number.isFinite(this.last) && now - this.last > Math.max(3000, 3 * this.interval)
  }

  reset() {
    this.masks = []
    this.last = -Infinity
    this.interval = 0
    this.wave.reset()
  }

  accept(scene: Scene, now: number) {
    if (this.isStale(now) || scene.width !== this.size[0] || scene.height !== this.size[1]) this.reset()
    if (Number.isFinite(this.last)) {
      const elapsed = now - this.last
      this.interval = this.interval ? 0.8 * this.interval + 0.2 * elapsed : elapsed
    }
    this.interval = Math.max(this.interval, scene.frameIntervalMs ?? 0)
    const grace = Math.max(350, 2.5 * this.interval)
    const recent = this.masks.filter(m => m.seenAt === this.last || now - m.seenAt <= grace)
    const visible = updateMasks(recent, scene, now, () => ++this.nextId)
    const seen = new Set(visible.map(m => m.id))
    const missing = recent.filter(m => !seen.has(m.id) && now - m.seenAt <= grace)
    const masks = [...visible, ...missing]
    this.wave.update(masks, this.masks, now, Math.hypot(scene.width, scene.height))
    this.masks = masks
    this.size = [scene.width, scene.height]
    this.last = now
  }
}

const groupLayout = [
  [.17, .45], [.34, .68], [.51, .32], [.68, .64], [.84, .39],
]

export function demoScene(t: number, aspect = 16 / 9, group = false): Scene {
  const width = Math.min(1280, Math.max(760, aspect * 720))
  const cycle = t % (group ? 6800 : 10000)
  const gap = Math.min(400, width * .45)
  const layout = group ? groupLayout : [[.5 - gap / (2 * width), 340 / 720], [.5 + gap / (2 * width), 340 / 720]]
  const halfWidth = group ? Math.min(80, width * .075) : 130
  const halfHeight = halfWidth * 167 / 130
  const faces = layout.map(([cx, cy], i): Face => {
    const x = width * cx + (group ? 10 : 34) * Math.sin(t / 1450 + 2 * i)
    const y = 720 * cy + (group ? 10 : 23) * Math.cos(t / 1750 + i)
    const happy = group ? cycle > 1450 + i * 165 && cycle < 4850 : cycle > 3200 + 750 * i && cycle < 8100
    const expression = happy ? 'радость' : i % 2 ? 'удивление' : 'нейтрально'
    const scores = Object.fromEntries(expressions.map(e => [e, e === expression ? 0.95 : 0.01])) as Scores
    return {
      box: [x - halfWidth, y - halfHeight, x + halfWidth, y + halfHeight],
      points: [[x - 32, y - 18], [x + 32, y - 18 + 11 * Math.sin(t / 1300 + i)], [x + 11 * Math.cos(t / 1600), y + 8]],
      scores,
    }
  })
  return { width, height: 720, faces }
}
