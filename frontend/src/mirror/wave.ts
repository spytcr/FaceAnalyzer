import type { Mask } from './scene'

export const waveDuration = 1800

export interface Ring {
  x: number
  y: number
  started: number
  reach: number
}

export function radiusAt(ring: Ring, time: number) {
  return ring.reach * Math.max(0, Math.min(1, (time - ring.started) / waveDuration))
}

export class SmileWave {
  rings: Ring[] = []
  private emitted = new Set<number>()

  reset() {
    this.rings = []
    this.emitted.clear()
  }

  update(masks: Mask[], previous: Mask[], now: number, reach: number) {
    if (masks.length < 3) {
      this.reset()
      return
    }

    const smiling = masks.filter(m => m.seenAt === now && m.smilingSince !== null)
    const emit = (m: Mask) => {
      this.rings.push({ x: m.x, y: m.y, started: now, reach })
      this.emitted.add(m.id)
    }

    // Test the whole distance travelled between camera frames, even on a slow feed.
    // New rings participate from the next update, independent of detector ordering.
    const incoming = this.rings.slice()
    for (const mask of smiling) {
      if (this.emitted.has(mask.id)) continue
      const lastSeen = previous.find(old => old.id === mask.id)?.seenAt ?? now
      const hit = incoming.some(ring => {
        const since = Math.max(lastSeen, mask.smilingSince!, ring.started)
        if (since > ring.started + waveDuration) return false
        const d = Math.hypot(mask.x - ring.x, mask.y - ring.y)
        const edge = Math.min(mask.w, mask.h) / 2
        return radiusAt(ring, since) <= d + edge && radiusAt(ring, now) >= d - edge
      })
      if (hit) emit(mask)
    }

    // A briefly occluded participant can still confirm a crossing on return.
    this.rings = this.rings.filter(r => now - r.started < waveDuration || masks.some(m =>
      m.seenAt < now && m.seenAt < r.started + waveDuration && m.smilingSince !== null && !this.emitted.has(m.id)))
    if (this.rings.length) return

    this.emitted.clear()
    const first = smiling.filter(m => previous.length < 3 ||
      !previous.some(old => old.id === m.id && old.smilingSince !== null))
      .sort((a, b) => a.smilingSince! - b.smilingSince! || a.id - b.id)[0]
    if (first) emit(first)
  }
}
