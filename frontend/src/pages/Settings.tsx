import { useCallback, useEffect, useState } from 'react';

interface Camera {
  id: number;
  name: string;
  url: string;
  type: string;
  username?: string;
  is_active: boolean;
}

interface DiscoveredCamera {
  name: string;
  url: string;
  type: string;
  onvif_url?: string;
}

const TYPE_LABELS: Record<string, string> = {
  usb:  'USB камера',
  rtsp: 'RTSP поток',
  file: 'Видеофайл',
};

export function Settings() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [discovered, setDiscovered] = useState<DiscoveredCamera[]>([]);
  const [discovering, setDiscovering] = useState(false);
  const [discoveryMessage, setDiscoveryMessage] = useState('');
  const [listError, setListError] = useState(false);
  const [newCam, setNewCam] = useState({ name: '', url: '', type: 'rtsp', username: '', password: '' });

  // Список камер загружает единственный эффект; мутации дёргают refresh().
  const [reloadToken, setReloadToken] = useState(0);
  const refresh = useCallback(() => setReloadToken(t => t + 1), []);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/cameras/')
      .then(async r => {
        if (!r.ok) throw new Error();
        const data = await r.json();
        if (!Array.isArray(data)) throw new Error();
        if (!cancelled) {
          setCameras(data);
          setListError(false);
        }
      })
      .catch(() => { if (!cancelled) setListError(true); });
    return () => { cancelled = true; };
  }, [reloadToken]);

  const discoverCameras = async () => {
    setDiscovering(true);
    setDiscovered([]);
    setDiscoveryMessage('');
    try {
      const res = await fetch('/api/cameras/discover', { method: 'POST' });
      if (!res.ok) {
        setDiscoveryMessage([502, 503, 504].includes(res.status)
          ? 'Сервер FaceAnalyzer недоступен. Проверьте запуск бэкенда и повторите поиск.'
          : `Поиск завершился ошибкой сервера (HTTP ${res.status}).`);
        return;
      }
      const data: DiscoveredCamera[] = await res.json();
      if (!Array.isArray(data)) throw new Error();
      setDiscovered(data);
      if (data.length === 0) setDiscoveryMessage('Камеры не найдены. Проверьте подключение и разрешение на доступ к камере на компьютере с бэкендом.');
      refresh();
    } catch {
      setDiscoveryMessage('Не удалось получить ответ от FaceAnalyzer. Проверьте соединение и повторите поиск.');
    } finally {
      setDiscovering(false);
    }
  };

  const addDiscovered = async (cam: DiscoveredCamera) => {
    const res = await fetch('/api/cameras/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: cam.name, url: cam.url, type: cam.type }),
    });
    if (res.ok) {
      refresh();
      setDiscovered(prev => prev.filter(c => c.url !== cam.url));
    }
  };

  const addManual = async () => {
    if (!newCam.name.trim() || !newCam.url.trim()) {
      alert('Заполните название и URL/индекс');
      return;
    }
    const body: Record<string, string> = { name: newCam.name, url: newCam.url, type: newCam.type };
    if (newCam.username) body.username = newCam.username;
    if (newCam.password) body.password = newCam.password;

    const res = await fetch('/api/cameras/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      refresh();
      setNewCam({ name: '', url: '', type: 'rtsp', username: '', password: '' });
    } else {
      alert('Ошибка при добавлении камеры');
    }
  };

  const deleteCamera = async (id: number) => {
    if (!confirm('Удалить камеру?')) return;
    await fetch(`/api/cameras/${id}`, { method: 'DELETE' });
    refresh();
  };

  return (
    <div>
      <h1 className="page-title">Настройки</h1>

      {/* Автоматический поиск */}
      <div className="card">
        <h3>Поиск камер в сети</h3>
        <p style={{ color: '#666', fontSize: '14px', marginBottom: '12px' }}>
          Сканирует USB-порты и локальную сеть (WS-Discovery / ONVIF). Требует нескольких секунд.
        </p>
        <button onClick={discoverCameras} disabled={discovering} style={{ background: '#2196F3' }}>
          {discovering ? 'Идёт поиск…' : 'Найти камеры автоматически'}
        </button>
        {discoveryMessage && <p role="status" style={{ marginTop: '12px' }}>{discoveryMessage}</p>}

        {discovered.length > 0 && (
          <div style={{ marginTop: '16px' }}>
            <h4 style={{ marginBottom: '8px' }}>Найдено:</h4>
            {discovered.map((cam, i) => {
              const added = cameras.some(c => c.type === cam.type && c.url === cam.url);
              return (
                <div key={i} style={{
                  display: 'flex', gap: '10px', alignItems: 'center',
                  padding: '8px 12px', background: '#f4f9ff', borderRadius: '6px', marginBottom: '6px',
                }}>
                  <span style={{ flex: 1 }}>
                    <b>{cam.name}</b> — <code style={{ fontSize: '12px' }}>{cam.url}</code>
                  </span>
                  {added ? <span>Уже добавлена</span> : (
                    <button onClick={() => addDiscovered(cam)} style={{ background: '#27ae60', padding: '4px 12px', fontSize: '12px' }}>
                      Добавить
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Список камер */}
      <div className="card">
        <h3>Источники видео</h3>
        <table style={{ width: '100%', borderCollapse: 'collapse', marginBottom: '24px' }}>
          <thead>
            <tr style={{ background: '#f0f0f0', borderBottom: '2px solid #ddd' }}>
              <th style={{ padding: '12px', textAlign: 'left' }}>Название</th>
              <th style={{ padding: '12px', textAlign: 'left' }}>Тип</th>
              <th style={{ padding: '12px', textAlign: 'left' }}>URL / ID</th>
              <th style={{ padding: '12px', textAlign: 'left' }}>Логин</th>
              <th style={{ padding: '12px', textAlign: 'center' }}>Действие</th>
            </tr>
          </thead>
          <tbody>
            {cameras.length === 0 && (
              <tr>
                <td colSpan={5} style={{ padding: '20px', textAlign: 'center', color: '#999' }}>
                  {listError ? 'Не удалось загрузить список камер' : 'Камеры не добавлены'}
                </td>
              </tr>
            )}
            {cameras.map((cam, idx) => (
              <tr key={cam.id} style={{ borderBottom: '1px solid #eee', background: idx % 2 === 0 ? '#fafafa' : 'white' }}>
                <td style={{ padding: '10px' }}>{cam.name}</td>
                <td style={{ padding: '10px' }}>{TYPE_LABELS[cam.type] ?? cam.type}</td>
                <td style={{ padding: '10px', fontFamily: 'monospace', fontSize: '12px' }}>{cam.url}</td>
                <td style={{ padding: '10px', fontSize: '13px', color: '#666' }}>{cam.username ?? '—'}</td>
                <td style={{ padding: '10px', textAlign: 'center' }}>
                  <button onClick={() => deleteCamera(cam.id)} style={{ background: '#e74c3c', padding: '4px 12px' }}>
                    Удалить
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <h3 style={{ marginTop: '24px' }}>Добавить вручную</h3>
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginTop: '12px' }}>
          <input
            type="text" placeholder="Название" value={newCam.name}
            onChange={e => setNewCam({ ...newCam, name: e.target.value })}
            style={{ flex: 1, minWidth: '140px' }}
          />
          <input
            type="text" placeholder="URL (rtsp://…) или индекс (0, 1…)" value={newCam.url}
            onChange={e => setNewCam({ ...newCam, url: e.target.value })}
            style={{ flex: 2, minWidth: '200px' }}
          />
          <select
            value={newCam.type} onChange={e => setNewCam({ ...newCam, type: e.target.value })}
            style={{ minWidth: '130px' }}
          >
            <option value="usb">USB камера</option>
            <option value="rtsp">RTSP поток</option>
            <option value="file">Видеофайл</option>
          </select>
          <input
            type="text" placeholder="Логин" value={newCam.username}
            onChange={e => setNewCam({ ...newCam, username: e.target.value })}
            style={{ minWidth: '110px' }}
          />
          <input
            type="password" placeholder="Пароль" value={newCam.password}
            onChange={e => setNewCam({ ...newCam, password: e.target.value })}
            style={{ minWidth: '110px' }}
          />
          <button onClick={addManual} style={{ background: '#27ae60' }}>Добавить</button>
        </div>
        <p style={{ marginTop: '8px', color: '#888', fontSize: '12px' }}>
          Для Hikvision RTSP: rtsp://&lt;ip&gt;:554/Streaming/Channels/101
        </p>
      </div>
    </div>
  );
}
