import { palette, smilePair } from './scene'
import type { Mask } from './scene'

type Brush = CanvasRenderingContext2D
const tau = 2 * Math.PI

function dot(c: Brush, x: number, y: number, radius: number) {
  c.beginPath()
  c.arc(x, y, radius, 0, tau)
  c.fill()
}

// Curved rows of light follow a tapered head, with relief at the cheeks, sockets and nose.
function portrait(c: Brush, mask: Mask, t: number) {
  c.save()
  c.translate(mask.x, mask.y)
  c.rotate(mask.tilt)
  c.scale(mask.w / 2, mask.h / 2)
  const color = palette[mask.expression]
  const halo = c.createRadialGradient(0, 0, 0.1, 0, 0, 1.65)
  halo.addColorStop(0, color + '21')
  halo.addColorStop(1, color + '00')
  c.fillStyle = halo
  c.fillRect(-1.7, -1.7, 3.4, 3.4)
  c.lineWidth = 0.009
  c.strokeStyle = c.fillStyle = color
  const turn = mask.turn * 2.4
  for (let row = 1; row < 40; row++) {
    const lat = row * Math.PI / 40
    const y = -Math.cos(lat)
    const ring = Math.sin(lat)
    const jaw = 1 - 0.27 * Math.max(y, 0)
    c.beginPath()
    for (let j = 0; j <= 38; j++) {
      const lon = -1.52 + 3.04 * j / 38
      const x = Math.sin(lon) * ring * jaw
      const z = Math.cos(lon) * ring
      const nose = Math.exp(-x*x*32 - (y-0.09)**2 * 10)
      const socket = Math.exp(-((Math.abs(x)-0.4)**2)*22 - (y+0.19)**2 * 75)
      const px = x*Math.cos(turn) + (z + 0.32*nose - 0.14*socket)*Math.sin(turn)
      const py = y + z*0.08 + 0.15*nose - 0.105*socket
      if (j === 0) c.moveTo(px, py)
      else c.lineTo(px, py)
    }
    c.globalAlpha = 0.26 + 0.34 * (0.5 + 0.5 * Math.cos(lat * 2 + t/1500))
    c.stroke()
  }
  c.translate(Math.sin(turn) * 0.92, 0)
  c.globalAlpha = 0.97
  c.lineWidth = 0.028
  c.lineCap = 'round'
  const happy = mask.expression === 'радость'
  const surprised = mask.expression === 'удивление'
  for (const sign of [-1, 1]) {
    const x = sign * 0.38
    c.beginPath()
    c.moveTo(x-0.14, -0.15)
    c.quadraticCurveTo(x, happy ? -0.31 : -0.22, x+0.14, -0.15)
    c.stroke()
    if (!happy) dot(c, x, -0.15, surprised ? 0.05 : 0.028)
  }
  c.beginPath()
  if (surprised) c.ellipse(0, 0.49, 0.115, 0.135, 0, 0, tau)
  else {
    c.moveTo(-0.25, 0.46)
    c.quadraticCurveTo(0, happy ? 0.77 : mask.expression === 'грусть' ? 0.32 : 0.50, 0.25, 0.46)
  }
  c.stroke()
  c.restore()

  if (happy) {
    c.fillStyle = color
    for (let i = 0; i < 24; i++) {
      const phase = (t / 1500 + i * 0.618) % 1
      const a = i * 2.4 + mask.id
      c.globalAlpha = 1 - phase
      dot(c, mask.x + Math.cos(a)*mask.w*(0.52+phase*0.6),
        mask.y + Math.sin(a)*mask.h*(0.48+phase*0.45), mask.w*(0.005+phase*0.004))
    }
    c.globalAlpha = 1
  }
}

export function paint(c: Brush, width: number, height: number, masks: Mask[], source: [number, number],
  time: number, lastFrame: number) {
  c.clearRect(0, 0, width, height)
  const scale = Math.min(width / source[0], height / source[1])
  c.save()
  c.translate((width-source[0]*scale)/2, (height-source[1]*scale)/2)
  c.scale(scale, scale)
  const [a, b] = smilePair(masks)
  if (a && b) {
    const midpoint = { x: (a.x+b.x)/2, y: (a.y+b.y)/2 }
    const start = a.smilingSince !== null && b.smilingSince !== null ? Math.max(a.smilingSince, b.smilingSince) : null
    // Progress is backed by fresh detections, so a frozen camera cannot complete the gesture.
    const hold = start === null ? 0 : Math.max(0, lastFrame - start)
    c.lineWidth = 1.3 / scale
    c.strokeStyle = hold > 0 ? '#ffd17399' : '#91d6cc45'
    c.beginPath()
    c.moveTo(a.x, a.y)
    c.lineTo(b.x, b.y)
    c.stroke()
    if (hold > 0) {
      c.fillStyle = '#ffdf95'
      for (const m of [a, b]) {
        const p = Math.min(hold/1000, 1)
        dot(c, m.x + (midpoint.x-m.x)*p, m.y + (midpoint.y-m.y)*p, 3.5 / scale)
      }
      if (hold >= 1000 && hold < 2300) {
        const p = (hold-1000)/1300
        for (let i = 0; i < 56; i++) {
          const r = (8 + 138*p) * (0.45 + ((i*17)%29)/29)
          c.globalAlpha = 1-p
          dot(c, midpoint.x + Math.cos(i*2.4)*r, midpoint.y + Math.sin(i*2.4)*r, 2.3/scale)
        }
        c.globalAlpha = 1
      }
    }
  }
  for (const mask of masks) portrait(c, mask, time)
  c.restore()
}
