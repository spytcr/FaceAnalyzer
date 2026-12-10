import { palette } from './scene'
import type { Mask } from './scene'
import { radiusAt, waveDuration } from './wave'
import type { Ring } from './wave'

type Brush = CanvasRenderingContext2D
const ink = '#292821'
const paper = '#fff3d4'
const tau = Math.PI * 2

// Two silhouettes drawn in a 100 × 128 block. Reuse the cuts on every frame.
const plates = [
  new Path2D('M-46 -41 Q-43 -61 -23 -64 Q3 -70 30 -60 L45 -48 Q51 -26 45 3 L39 35 Q26 57 5 65 L-10 62 Q-30 52 -41 31 L-48 5 Z'),
  new Path2D('M-44 -46 Q-30 -64 -5 -64 Q27 -66 43 -45 L49 -16 L45 20 Q39 42 17 58 L3 66 Q-17 63 -33 46 L-45 21 L-49 -10 Z'),
]
const shadow = new Path2D('M19 -72 Q50 -38 34 -15 L24 -3 L37 -8 Q43 12 23 32 Q31 47 0 70 L55 69 L57 -72 Z')
const bridge = new Path2D('M-1 -18 Q2 -10 1 -2 L-5 17 Q0 21 9 15 L4 14 Z')
const eye = new Path2D('M-12 0 Q-3 -9 11 -2 Q4 7 -5 5 Z')
const almond = new Path2D('M-12 0 Q-2 -12 11 0 Q3 11 -6 6 Z')
const lid = new Path2D('M-12 2 Q-4 -9 10 -3 Q-3 -4 -10 4 Z')

function oval(c: Brush, x: number, y: number, rx: number, ry: number) {
  c.beginPath()
  c.ellipse(x, y, rx, ry, 0, 0, tau)
  c.fill()
}

function portrait(c: Brush, mask: Mask, time: number) {
  const shape = plates[mask.id % plates.length]
  const e = mask.expression
  const happy = e === 'радость'
  const wide = e === 'удивление' || e === 'страх'
  c.save()
  c.translate(mask.x, mask.y)
  c.rotate(mask.tilt)
  c.scale(mask.w / 100, mask.h / 128)
  c.save()
  c.translate(2.4, 2.8)
  c.fillStyle = ink
  c.fill(shape)
  c.restore()
  c.fillStyle = palette[e]
  c.fill(shape)
  c.save()
  c.clip(shape)
  c.fillStyle = ink
  c.fill(shadow)

  // Narrow cuts across the temple and cheek leave the colour of the paper visible.
  c.strokeStyle = paper
  c.lineWidth = 0.9
  c.beginPath()
  for (let i = 0; i < 9; i++) {
    c.moveTo(-44 + i * 2.9, -38 - i * 0.9)
    c.quadraticCurveTo(-40 + i * 3, -48 - i, -33 + i * 3.4, -52 - i * 1.1)
  }
  for (let i = 0; i < 7; i++) {
    c.moveTo(29 + i * 1.7, 18 - i * 2.3)
    c.lineTo(22 + i * 1.9, 29 - i * 2.1)
  }
  c.stroke()

  c.translate(mask.turn * 32, 0)
  c.fillStyle = ink
  c.fill(bridge)
  c.strokeStyle = ink
  c.lineWidth = 1.2
  c.beginPath()
  c.moveTo(-38, 7)
  c.quadraticCurveTo(-25, 4, -18, 9)
  c.stroke()
  for (const side of [-1, 1]) {
    c.save()
    c.translate(side * 20, -12)
    c.scale(side, 1)
    c.fillStyle = ink
    const lift = wide ? -6 : e === 'злость' ? 5 : e === 'грусть' ? -4 : 0
    c.beginPath()
    c.moveTo(-11, -7 + lift)
    c.quadraticCurveTo(-3, -21 + lift, 13, -12)
    c.lineTo(11, -10)
    c.quadraticCurveTo(-2, -15 + lift, -10, -5 + lift)
    c.fill()
    if (happy) c.fill(lid)
    else {
      const cut = wide ? almond : eye
      c.fillStyle = paper
      c.fill(cut)
      c.stroke(cut)
      c.fillStyle = ink
      oval(c, -1 + side * mask.turn * 8, -0.5, wide ? 3.1 : 3.7, wide ? 4.1 : 3.5)
    }
    c.restore()
  }

  c.fillStyle = ink
  c.beginPath()
  if (wide) {
    oval(c, 0, 34, e === 'страх' ? 6 : 8, e === 'страх' ? 7 : 12)
  } else {
    const corners = happy ? 23 : e === 'грусть' ? 38 : 32
    c.moveTo(-17, corners)
    c.quadraticCurveTo(-2, happy ? 37 : 26, 16, corners - 2)
    c.quadraticCurveTo(3, happy ? 55 : 39, -17, corners)
    c.fill()
    if (happy) {
      c.fillStyle = paper
      c.beginPath()
      c.moveTo(-11, 28)
      c.quadraticCurveTo(2, 33, 11, 26)
      c.quadraticCurveTo(2, 37, -11, 28)
      c.fill()
    }
  }
  c.restore()
  c.strokeStyle = ink
  c.lineWidth = 1.4
  c.stroke(shape)

  if (happy) {
    c.strokeStyle = '#994120'
    c.lineWidth = 2
    for (let i = 0; i < 10; i++) {
      const phase = (time / 1300 + i * 0.37) % 1
      const angle = i * tau / 10 + mask.id
      c.globalAlpha = 1 - phase
      c.beginPath()
      c.moveTo(Math.cos(angle) * (54 + phase * 18), Math.sin(angle) * (70 + phase * 18))
      c.lineTo(Math.cos(angle) * (58 + phase * 24), Math.sin(angle) * (75 + phase * 24))
      c.stroke()
    }
  }
  c.restore()
}

export function paint(c: Brush, width: number, height: number, masks: Mask[], source: [number, number],
  time: number, rings: Ring[]) {
  c.clearRect(0, 0, width, height)
  const scale = Math.min(width / source[0], height / source[1])
  if (scale <= 0) return
  c.save()
  c.translate((width-source[0]*scale)/2, (height-source[1]*scale)/2)
  c.scale(scale, scale)
  if (masks.length === 2) {
    const [a, b] = masks
    const midX = (a.x + b.x) / 2
    const midY = (a.y + b.y) / 2
    const start = a.smilingSince !== null && b.smilingSince !== null ? Math.max(a.smilingSince, b.smilingSince) : null
    const hold = start === null ? 0 : Math.max(0, Math.min(a.seenAt, b.seenAt) - start)
    const progress = Math.min(hold / 1000, 1)
    const sag = Math.min(70, Math.abs(b.x - a.x) * .16) * (1 - progress)
    c.strokeStyle = hold > 0 ? '#923d26' : '#65563f'
    c.lineWidth = 1.4 / scale
    c.beginPath()
    c.moveTo(a.x, a.y)
    c.quadraticCurveTo(midX, midY + sag, b.x, b.y)
    c.stroke()
    if (hold > 0) {
      c.fillStyle = '#923d26'
      for (const p of [progress / 2, 1 - progress / 2]) {
        oval(c, a.x + (b.x-a.x)*p, a.y + (b.y-a.y)*p + 2*p*(1-p)*sag, 3/scale, 3/scale)
      }
      if (hold >= 1000 && hold < 2200) {
        const p = (hold-1000)/1200
        c.globalAlpha = 1 - p
        c.lineWidth = 3 / scale
        c.beginPath()
        for (let i = 0; i < 20; i++) {
          const angle = i * tau / 20
          const radius = (8 + 75*p) * (i % 2 ? .72 : 1)
          c.moveTo(midX + Math.cos(angle)*radius, midY + Math.sin(angle)*radius)
          c.lineTo(midX + Math.cos(angle)*(radius+16), midY + Math.sin(angle)*(radius+16))
        }
        c.stroke()
        c.globalAlpha = 1
      }
    }
  } else if (masks.length >= 3) {
    c.strokeStyle = '#923d26'
    for (const ring of rings) {
      const progress = (time - ring.started) / waveDuration
      if (progress < 0 || progress >= 1) continue
      c.globalAlpha = .85 * (1 - progress) ** 2
      c.lineWidth = (2.5 - progress) / scale
      c.beginPath()
      c.arc(ring.x, ring.y, radiusAt(ring, time), 0, tau)
      c.stroke()
    }
    c.globalAlpha = 1
  }
  for (const mask of masks) portrait(c, mask, time)
  c.restore()
}
