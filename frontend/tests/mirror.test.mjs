import assert from 'node:assert/strict'
import test from 'node:test'
import { MirrorScene, palette } from '../src/mirror/scene.ts'

const scores = Object.fromEntries(Object.keys(palette).map(e => [e, Number(e === 'радость')]))
function frame(positions, frameIntervalMs = 0) {
  const faces = positions.map(x => ({ box: [x, 20, x + 40, 80], points: [], scores }))
  return { width: 1000, height: 600, faces, frameIntervalMs }
}

test('a slow duo keeps its thread through a missed scene and a missed face', () => {
  const stage = new MirrorScene()
  const duo = frame([100, 400], 1700)
  stage.accept(duo, 0)
  const ids = stage.masks.map(m => m.id)
  stage.accept(duo, 3400)
  stage.accept(frame([400], 1700), 5100)
  assert.equal(stage.masks.length, 2)
  assert.equal(Math.min(...stage.masks.map(m => m.seenAt)), 3400)
  stage.accept(duo, 6800)
  assert.deepEqual(stage.masks.map(m => m.id), ids)
  assert.deepEqual(stage.masks.map(m => m.smilingSince), [0, 0])
  assert.equal(stage.wave.rings.length, 0)
  assert.ok(stage.isStale(30000))
  stage.accept(duo, 30000)
  assert.deepEqual(stage.masks.map(m => m.smilingSince), [30000, 30000])
})

test('a missing third participant relays once, including a crossing during the gap', () => {
  const stage = new MirrorScene()
  const group = frame([100, 300, 500])
  stage.accept(group, 0)
  const original = stage.masks.map(m => m.id)
  for (let t = 100; t <= 500; t += 100) stage.accept(group, t)
  stage.accept(frame([100, 300]), 600)
  stage.accept(frame([100, 300]), 700)
  assert.equal(stage.masks.length, 3)
  stage.accept(group, 800)
  assert.deepEqual(stage.masks.map(m => m.id), original)
  assert.equal(stage.wave.rings.length, 3)
  assert.equal(stage.wave.rings.filter(r => r.started === 800).length, 1)
  for (let t = 900; t <= 4000; t += 100) stage.accept(group, t)
  stage.accept(frame([100, 300]), 4100)
  stage.accept(group, 4200)
  assert.equal(stage.wave.rings.length, 0)
  for (let t = 4300; t <= 4700; t += 100) stage.accept(frame([100, 300]), t)
  assert.equal(stage.masks.length, 2)
})

test('a group of 15 relays a single wave after a dropped slow frame', () => {
  const stage = new MirrorScene()
  const group = frame(Array.from({ length: 15 }, (_, i) => i * 60), 1700)
  stage.accept(group, 0)
  stage.accept(group, 3400)
  assert.equal(stage.wave.rings.length, 14)
  assert.equal(new Set(stage.wave.rings.map(r => r.x)).size, 14)
  stage.accept(group, 5100)
  stage.accept(group, 6800)
  assert.equal(stage.wave.rings.length, 0)
})
