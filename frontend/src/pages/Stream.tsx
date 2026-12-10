import { useEffect, useRef, useState } from 'react';
import { usePageVisible } from '../usePageVisible';

interface Camera {
  id: number;
  name: string;
  type: string;
}

interface PipelineMetrics {
  input_fps: number;
  processing_fps: number;
  latency_ms: number;
  latency_p95_ms: number;
  dropped_frames: number;
  processed_frames: number;
  faces: number;
}

/** Тот же origin, что и страница: в dev проксирует Vite (server.proxy.ws), в prod — reverse-proxy. */
function streamUrl(cameraId: number, resume: boolean): string {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}/api/stream/${cameraId}/ws?resume=${resume}`;
}

export function Stream() {
  const visible = usePageVisible();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const manualStart = useRef(false);

  const [cameras, setCameras] = useState<Camera[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  // Камера, для которой открыт сокет; null — трансляция выключена.
  const [streamingId, setStreamingId] = useState<number | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState('');
  const [fps, setFps] = useState(0);
  const [metrics, setMetrics] = useState<PipelineMetrics | null>(null);
  // Инкремент по кнопке «Обновить» перезапускает загрузку списка камер.
  const [reloadToken, setReloadToken] = useState(0);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const data: Camera[] = await (await fetch('/api/cameras/')).json();
        if (cancelled) return;
        setCameras(data);
        // Сохраняем выбор пользователя, если камера ещё существует.
        setSelectedId(prev =>
          prev !== null && data.some(c => c.id === prev) ? prev : data[0]?.id ?? null
        );
      } catch {
        if (!cancelled) setError('Не удалось загрузить список камер');
      }
    })();
    return () => { cancelled = true; };
  }, [reloadToken]);

  // Жизненный цикл сокета целиком в одном эффекте: остановка, смена камеры и
  // размонтирование страницы закрывают соединение через общий cleanup.
  useEffect(() => {
    if (streamingId === null || !visible) return;

    // Canvas живёт столько же, сколько страница, поэтому захватываем узел один
    // раз — и рисование, и очистка в cleanup работают с одной и той же ссылкой.
    const canvas = canvasRef.current;
    const ws = new WebSocket(streamUrl(streamingId, !manualStart.current));
    manualStart.current = false;
    ws.binaryType = 'arraybuffer';

    let framesThisSecond = 0;
    let received = 0;
    let displayed = 0;
    let disposed = false;
    let lastFpsUpdate = performance.now();
    const fpsTimer = setInterval(() => {
      const now = performance.now();
      setFps(Math.round(framesThisSecond * 1000 / (now - lastFpsUpdate)));
      lastFpsUpdate = now;
      framesThisSecond = 0;
    }, 1000);
    const metricsTimer = setInterval(async () => {
      try {
        const response = await fetch(`/api/cameras/${streamingId}/status`);
        const status = await response.json();
        setMetrics(status.metrics ?? null);
        if (status.error) setError(status.error);
      } catch { /* WebSocket state remains the primary connection indicator. */ }
    }, 1000);

    ws.onopen = () => { setConnected(true); setError(''); };
    ws.onerror = () => setError('Ошибка WebSocket-соединения');
    ws.onclose = event => {
      if (disposed) return;
      setConnected(false);
      if (event.code === 1000) setStreamingId(null);
    };

    ws.onmessage = (e: MessageEvent<ArrayBuffer>) => {
      const sequence = ++received;
      const objectUrl = URL.createObjectURL(new Blob([e.data], { type: 'image/jpeg' }));
      const img = new Image();
      // Освобождаем blob в обеих ветках — иначе битый кадр течёт памятью.
      const release = () => URL.revokeObjectURL(objectUrl);

      img.onload = () => {
        if (!disposed && sequence > displayed && canvas) {
          if (canvas.width !== img.width || canvas.height !== img.height) {
            canvas.width = img.width;
            canvas.height = img.height;
          }
          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.drawImage(img, 0, 0);
            displayed = sequence;
            framesThisSecond++;
          }
        }
        release();
      };
      img.onerror = release;
      img.src = objectUrl;
    };

    return () => {
      disposed = true;
      clearInterval(fpsTimer);
      clearInterval(metricsTimer);
      ws.close();
      setConnected(false);
      setFps(0);
      setMetrics(null);
      canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [streamingId, visible]);

  const isStreaming = streamingId !== null;

  return (
    <div>
      <h1 className="page-title">Видеотрансляция</h1>

      <div className="card">
        <div style={{ marginBottom: '16px', display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
          <label style={{ fontWeight: 500 }}>Камера:</label>
          <select
            value={selectedId ?? ''}
            onChange={e => setSelectedId(Number(e.target.value))}
            disabled={isStreaming}
            style={{ flex: 1, maxWidth: '320px' }}
          >
            {cameras.length === 0 && <option value="">— нет камер —</option>}
            {cameras.map(c => (
              <option key={c.id} value={c.id}>{c.name} [{c.type}]</option>
            ))}
          </select>
          <button
            onClick={() => setReloadToken(t => t + 1)}
            disabled={isStreaming}
            style={{ background: '#2196F3' }}
          >
            Обновить
          </button>
        </div>

        <div style={{ marginBottom: '16px', display: 'flex', gap: '10px', alignItems: 'center' }}>
          {isStreaming ? (
            <button onClick={() => setStreamingId(null)} style={{ background: '#e74c3c' }}>
              Остановить
            </button>
          ) : (
            <button
              onClick={() => { manualStart.current = true; setStreamingId(selectedId); }}
              disabled={selectedId === null}
              style={{ background: '#27ae60' }}
            >
              Запустить трансляцию
            </button>
          )}
          {isStreaming && (
            <span style={{ color: '#666', fontSize: '13px' }}>
              {connected ? `${fps} FPS в браузере` : 'Подключение…'}
            </span>
          )}
        </div>

        {isStreaming && metrics && (
          <div className="stream-metrics">
            <span><b>{metrics.input_fps}</b> FPS вход</span>
            <span><b>{metrics.processing_fps}</b> FPS анализ</span>
            <span className={metrics.latency_p95_ms <= 300 ? 'metric-good' : 'metric-bad'}>
              <b>{metrics.latency_ms} мс</b> задержка (p95 {metrics.latency_p95_ms} мс)
            </span>
            <span><b>{metrics.dropped_frames}</b> кадров пропущено при анализе</span>
          </div>
        )}

        {error && (
          <p style={{ color: '#e74c3c', fontSize: '14px', marginBottom: '10px' }}>{error}</p>
        )}

        <div style={{
          background: '#000', borderRadius: '8px', overflow: 'hidden',
          minHeight: '400px', display: 'flex', justifyContent: 'center', alignItems: 'center',
          position: 'relative',
        }}>
          <canvas
            ref={canvasRef}
            style={{ maxWidth: '100%', maxHeight: '520px', display: connected ? 'block' : 'none' }}
          />
          {!connected && (
            <p style={{ color: '#aaa', position: 'absolute' }}>
              {cameras.length === 0
                ? 'Добавьте камеры в разделе «Настройки»'
                : isStreaming
                  ? 'Ожидание первого кадра…'
                  : 'Выберите камеру и нажмите «Запустить трансляцию»'}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
