import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { demoScene, palette, updateMasks } from '../mirror/scene'
import type { Mask, Scene } from '../mirror/scene'
import { paint } from '../mirror/draw'
import { SmileWave } from '../mirror/wave'
import { usePageVisible } from '../usePageVisible'
import './Mirror.css'

type Source = number | 'demo' | 'demo-group' | null
type Camera = { id: number; name: string }

function Stage({ source, idle }: { source: Source; idle: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [status, setStatus] = useState('Подключаем камеру…')
  const [count, setCount] = useState(0)

  useEffect(() => {
    const el = canvas.current
    const ctx = el?.getContext('2d')
    if (!el || !ctx || source === null) return
    let disposed = false
    let raf = 0
    let retry = 0
    let socket: WebSocket | null = null
    let masks: Mask[] = []
    const wave = new SmileWave()
    let size: [number, number] = [1280, 720]
    let last = -Infinity
    let next = 0
    let width = el.clientWidth
    let height = el.clientHeight
    const resize = () => {
      width = el.clientWidth
      height = el.clientHeight
      const ratio = Math.min(window.devicePixelRatio || 1, 2)
      el.width = Math.round(width * ratio)
      el.height = Math.round(height * ratio)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    }
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()

    const accept = (scene: Scene, now: number) => {
      const elapsed = now-last
      const sameFrameSize = size[0] === scene.width && size[1] === scene.height
      const continuous = elapsed < 1500 && sameFrameSize
      const previous = continuous ? masks : []
      if (!continuous) wave.reset()
      masks = updateMasks(previous, scene, now, elapsed, () => ++next)
      wave.update(masks, previous, now, last, Math.hypot(scene.width, scene.height))
      size = [scene.width, scene.height]
      last = now
      setCount(masks.length)
      setStatus('')
    }
    const connect = () => {
      setStatus('Подключаем камеру…')
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(`${protocol}//${location.host}/api/stream/${source}/mirror`)
      socket = ws
      ws.onmessage = event => {
        if (!disposed) accept(JSON.parse(event.data), performance.now())
      }
      ws.onclose = () => {
        if (disposed) return
        masks = []
        wave.reset()
        last = -Infinity
        setCount(0)
        setStatus('Камера недоступна. Восстанавливаем связь…')
        retry = window.setTimeout(connect, 3000)
      }
    }
    const started = performance.now()
    const draw = (now: number) => {
      if (typeof source === 'string' && now-last > 50) {
        accept(demoScene(now-started, width / Math.max(1, height), source === 'demo-group'), now)
      }
      if (Number.isFinite(last) && now-last > 2000) {
        masks = []
        last = -Infinity
        setCount(0)
        setStatus('Ожидаем кадр с камеры…')
      }
      paint(ctx, width, height, masks, size, now, last, wave.rings)
      raf = requestAnimationFrame(draw)
    }
    if (typeof source === 'number') connect()
    raf = requestAnimationFrame(draw)
    return () => {
      disposed = true
      observer.disconnect()
      cancelAnimationFrame(raf)
      clearTimeout(retry)
      socket?.close()
    }
  }, [source])

  const message = source === null ? idle : status || (count === 0 ? 'Подойди и улыбнись' :
    count === 1 ? 'Улыбнись своей маске' : count === 2 ? 'Попробуйте улыбнуться вместе' : 'Передайте волну улыбкой')
  return <section className="mirror-stage" aria-label="Интерактивная сцена">
    <div className="mirror-field">
      <canvas ref={canvas} aria-label="Маски участников" />
      {count === 0 && <p className="mirror-invitation" role="status">{message}</p>}
    </div>
    <footer className="mirror-caption">
      {count > 0 && <p className="mirror-instruction" role="status">{message}</p>}
      <ul className="mirror-key" aria-label="Цвета выражений лица">
        {Object.entries(palette).map(([name, color]) =>
          <li key={name}><i style={{ backgroundColor: color }} />{name}</li>)}
      </ul>
    </footer>
  </section>
}

export function Mirror() {
  const visible = usePageVisible()
  const [cameras, setCameras] = useState<Camera[]>([])
  const [source, setSource] = useState<Source>(() => {
    const demo = new URLSearchParams(location.search).get('demo')
    return demo === 'group' ? 'demo-group' : demo === '1' ? 'demo' : null
  })
  const [idle, setIdle] = useState('Загружаем камеры…')
  const [refresh, setRefresh] = useState(0)
  const [fullscreen, setFullscreen] = useState(false)
  const [screenError, setScreenError] = useState('')
  useEffect(() => {
    const abort = new AbortController()
    async function load() {
      try {
        const res = await fetch('/api/cameras/', { signal: abort.signal })
        if (!res.ok) throw new Error()
        const data: Camera[] = await res.json()
        if (abort.signal.aborted) return
        setCameras(data)
        setSource(prev => typeof prev === 'string' || data.some(c => c.id === prev) ? prev : data[0]?.id ?? null)
        setIdle('Добавьте камеру в настройках или включите демо')
      } catch {
        if (!abort.signal.aborted) setIdle('Сервер недоступен. Можно включить демо')
      }
    }
    void load()
    return () => abort.abort()
  }, [refresh])

  useEffect(() => {
    const sync = () => setFullscreen(Boolean(document.fullscreenElement))
    document.addEventListener('fullscreenchange', sync)
    return () => document.removeEventListener('fullscreenchange', sync)
  }, [])
  async function toggleScreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
      setScreenError('')
    } catch { setScreenError('Браузер заблокировал полноэкранный режим') }
  }
  return <div className="mirror">
    <header className="mirror-header">
      <div className="mirror-bar">
        <Link className="mirror-back" to="/">← Face Analyzer</Link>
        <button className="mirror-fullscreen" onClick={toggleScreen}>{fullscreen ? 'Свернуть' : 'На весь экран'}</button>
      </div>
      <div className="mirror-heading">
        <h1>Зеркало <em>мимики</em></h1>
        <div className="mirror-controls">
          <label htmlFor="mirror-source">Источник</label>
          <select id="mirror-source" value={source ?? ''} onChange={e => {
            const value = e.target.value
            setSource(value === 'demo' || value === 'demo-group' ? value : Number(value))
          }}>
            {cameras.length === 0 && <option value="" disabled>Выберите источник</option>}
            {cameras.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}
            <option value="demo">Демо без камеры</option>
            <option value="demo-group">Демо волны улыбок</option>
          </select>
          {cameras.length === 0 && <button className="mirror-reload" onClick={() => setRefresh(n => n+1)}>Обновить камеры</button>}
        </div>
      </div>
    </header>
    {screenError && <p role="alert">{screenError}</p>}
    {visible && <Stage key={source ?? 'idle'} source={source} idle={idle} />}
  </div>
}
