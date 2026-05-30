import { useEffect, useRef, useState, useCallback } from 'react';

interface BackendCamera {
  id: number;
  name: string;
  url: string;
  type: string;
  username?: string;
}

export function Stream() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const animFrameRef = useRef<number>(0);

  const [cameras, setCameras] = useState<BackendCamera[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [status, setStatus] = useState('');
  const [fps, setFps] = useState(0);

  useEffect(() => {
    loadCameras();
  }, []);

  const loadCameras = async () => {
    try {
      const res = await fetch('/api/cameras/');
      const data: BackendCamera[] = await res.json();
      setCameras(data);
      if (data.length > 0) setSelectedId(data[0].id);
    } catch {
      setStatus('Не удалось загрузить список камер');
    }
  };

  const stopStream = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    cancelAnimationFrame(animFrameRef.current);
    setIsStreaming(false);
    setStatus('');
    setFps(0);

    // Очищаем canvas
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, [selectedId]);

  // Останавливаем поток при смене камеры
  useEffect(() => {
    if (isStreaming) stopStream();
  }, [selectedId]); // eslint-disable-line

  const startStream = async () => {
    if (!selectedId) return;
    setStatus('Подключение…');

    const ws = new WebSocket(`ws://localhost:8000/api/stream/${selectedId}/ws`);
    wsRef.current = ws;
    ws.binaryType = 'arraybuffer';

    // FPS счётчик
    let frameCount = 0;
    const fpsInterval = setInterval(() => {
      setFps(frameCount);
      frameCount = 0;
    }, 1000);

    ws.onopen = () => {
      setIsStreaming(true);
      setStatus('');
    };

    ws.onmessage = (e: MessageEvent<ArrayBuffer>) => {
      frameCount++;
      const blob = new Blob([e.data], { type: 'image/jpeg' });
      const url = URL.createObjectURL(blob);
      const img = new window.Image();
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        // Подгоняем размер canvas под первый кадр
        if (canvas.width !== img.width || canvas.height !== img.height) {
          canvas.width = img.width;
          canvas.height = img.height;
        }
        canvas.getContext('2d')?.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
      };
      img.src = url;
    };

    ws.onerror = () => {
      setStatus('Ошибка WebSocket соединения');
      setIsStreaming(false);
      clearInterval(fpsInterval);
    };

    ws.onclose = () => {
      setIsStreaming(false);
      clearInterval(fpsInterval);
      setFps(0);
    };
  };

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
              <option key={c.id} value={c.id}>
                {c.name} [{c.type}]
              </option>
            ))}
          </select>
          <button onClick={loadCameras} disabled={isStreaming} style={{ background: '#2196F3' }}>
            Обновить
          </button>
        </div>


        <div style={{ marginBottom: '16px', display: 'flex', gap: '10px', alignItems: 'center' }}>
          {!isStreaming ? (
            <button onClick={startStream} disabled={!selectedId} style={{ background: '#27ae60' }}>
              Запустить трансляцию
            </button>
          ) : (
            <button onClick={stopStream} style={{ background: '#e74c3c' }}>
              Остановить
            </button>
          )}
          {isStreaming && (
            <span style={{ color: '#666', fontSize: '13px' }}>
              {fps} FPS
            </span>
          )}
        </div>

        {status && (
          <p style={{ color: status.startsWith('Ошибка') ? '#e74c3c' : '#888', fontSize: '14px', marginBottom: '10px' }}>
            {status}
          </p>
        )}

        <div style={{
          background: '#000', borderRadius: '8px', overflow: 'hidden',
          minHeight: '400px', display: 'flex', justifyContent: 'center', alignItems: 'center',
          position: 'relative',
        }}>
          <canvas
            ref={canvasRef}
            style={{ maxWidth: '100%', maxHeight: '520px', display: isStreaming ? 'block' : 'none' }}
          />
          {!isStreaming && (
            <p style={{ color: '#aaa', position: 'absolute' }}>
              {cameras.length === 0
                ? 'Добавьте камеры в разделе «Настройки»'
                : 'Выберите камеру и нажмите «Запустить трансляцию»'}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
