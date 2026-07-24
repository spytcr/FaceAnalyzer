import { useEffect, useState, type CSSProperties } from 'react';
import { Pie, Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  ArcElement,
  Tooltip,
  Legend,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  type ChartData,
  type ChartOptions,
} from 'chart.js';

ChartJS.register(ArcElement, Tooltip, Legend, CategoryScale, LinearScale, PointElement, LineElement, Title);

const EMOTION_COLORS: Record<string, string> = {
  'злость':     '#F44336',
  'страх':      '#9C27B0',
  'радость':    '#4CAF50',
  'нейтрально': '#9E9E9E',
  'грусть':     '#2196F3',
  'удивление':  '#FF9800',
};

const EMOTION_COLS = ['радость', 'грусть', 'злость', 'нейтрально', 'страх', 'удивление'];

// Безымянные кластеры приходят с name = null — показываем их по id.
const displayName = (p: { id: number; name: string | null }) => p.name ?? `Неизвестный #${p.id}`;

interface Camera { id: number; name: string }
interface Person { id: number; name: string | null }
interface OverviewData { labels: string[]; data: number[]; total: number }
// data может содержать null: в live-режиме бэкенд отдаёт null для секунд без
// сэмпла (см. /api/stats/timeline), spanGaps сшивает такие дырки.
interface TimelineData { labels: string[]; datasets: { label: string; data: (number | null)[] }[] }
interface PersonStat { id: number; name: string; [emotion: string]: number | string }

// Общие построители графиков

function buildLineData(timeline: TimelineData | null): ChartData<'line'> {
  if (!timeline?.labels.length) return { labels: [], datasets: [] };
  return {
    labels: timeline.labels,
    datasets: timeline.datasets.map(ds => ({
      label: ds.label,
      data: ds.data,
      borderColor: EMOTION_COLORS[ds.label] ?? '#aaa',
      backgroundColor: (EMOTION_COLORS[ds.label] ?? '#aaa') + '22',
      tension: 0.3,
      fill: true,
      // Сшиваем разрывы (null) от пропущенных секунд, чтобы линия не падала в ноль.
      // В истории null не бывает, так что на неё это не влияет.
      spanGaps: true,
    })),
  };
}

function buildPieData(overview: OverviewData | null): ChartData<'pie'> {
  if (!overview?.labels.length) {
    return { labels: ['Нет данных'], datasets: [{ data: [1], backgroundColor: ['#eee'], borderWidth: 0 }] };
  }
  return {
    labels: overview.labels,
    datasets: [{
      data: overview.data,
      backgroundColor: overview.labels.map(l => EMOTION_COLORS[l] ?? '#aaa'),
      borderWidth: 0,
    }],
  };
}

const lineOptions: ChartOptions<'line'> = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { position: 'top' } },
  scales: { y: { min: 0, max: 100, title: { display: true, text: '%' } } },
};

const liveLineOptions: ChartOptions<'line'> = {
  ...lineOptions,
  animation: false,
  elements: { point: { radius: 0 } },
};

const pieOptions: ChartOptions<'pie'> = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { position: 'bottom' },
    title: { display: true, text: 'Распределение эмоций (%)' },
  },
};

function btnStyle(active: boolean): CSSProperties {
  return {
    padding: '6px 14px',
    background: active ? '#2196F3' : '#e0e0e0',
    color: active ? 'white' : '#333',
    border: 'none',
    borderRadius: '6px',
    cursor: 'pointer',
    fontWeight: active ? 600 : 400,
  };
}

// Live: только живой график (последняя минута по секундам)

function LiveStats({ cameraId }: { cameraId: string }) {
  const [timeline, setTimeline] = useState<TimelineData | null>(null);
  const [persons, setPersons] = useState<Person[]>([]);
  const [personId, setPersonId] = useState('');

  useEffect(() => {
    fetch('/api/persons/').then(r => r.json()).then(setPersons).catch(() => {});
  }, []);

  useEffect(() => {
    const fetchTimeline = () => {
      const p = new URLSearchParams({ range: '1m' });
      if (cameraId) p.set('camera_id', cameraId);
      if (personId) p.set('person_id', personId);
      fetch(`/api/stats/timeline?${p}`).then(r => r.json()).then(setTimeline).catch(() => {});
    };
    fetchTimeline();
    const id = setInterval(fetchTimeline, 1000);
    return () => clearInterval(id);
  }, [cameraId, personId]);

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '16px', flexWrap: 'wrap', marginBottom: '16px' }}>
        <h3 style={{ margin: 0 }}>Динамика эмоций — Live</h3>
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <label style={{ fontWeight: 500 }}>Человек:</label>
            <select value={personId} onChange={e => setPersonId(e.target.value)}>
              <option value="">Все люди</option>
              {persons.map(p => <option key={p.id} value={p.id}>{displayName(p)}</option>)}
            </select>
          </div>
          <span style={{ color: '#888', fontSize: '13px' }}>последняя минута · обновление 1с</span>
        </div>
      </div>
      <div style={{ height: '400px' }}>
        {timeline?.labels.length
          ? <Line data={buildLineData(timeline)} options={liveLineOptions} />
          : <p style={{ textAlign: 'center', paddingTop: '60px', color: '#999' }}>
              {personId ? 'Этот человек сейчас не в кадре' : 'Ожидание данных…'}
            </p>
        }
      </div>
    </div>
  );
}

// История: один диапазон драйвит пирог + линию + таблицу

type HistRange = '1h' | '24h' | '7d' | '30d';

const HIST_RANGES: { value: HistRange; label: string }[] = [
  { value: '1h',  label: '1 час' },
  { value: '24h', label: '24 часа' },
  { value: '7d',  label: '7 дней' },
  { value: '30d', label: '30 дней' },
];

const HISTORY_REFRESH_MS = 60_000;

function HistoryStats({ cameraId }: { cameraId: string }) {
  const [range, setRange] = useState<HistRange>('24h');
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [timeline, setTimeline] = useState<TimelineData | null>(null);
  const [persons, setPersons] = useState<PersonStat[]>([]);

  useEffect(() => {
    const fetchAll = () => {
      const p = new URLSearchParams({ range });
      if (cameraId) p.set('camera_id', cameraId);
      fetch(`/api/stats/overview?${p}`).then(r => r.json()).then(setOverview).catch(() => {});
      fetch(`/api/stats/timeline?${p}`).then(r => r.json()).then(setTimeline).catch(() => {});
      fetch(`/api/stats/persons?${p}`).then(r => r.json()).then(setPersons).catch(() => {});
    };
    fetchAll();
    const id = setInterval(fetchAll, HISTORY_REFRESH_MS);
    return () => clearInterval(id);
  }, [range, cameraId]);

  return (
    <>
      {/* Диапазон */}
      <div className="card" style={{ display: 'flex', gap: '20px', flexWrap: 'wrap', alignItems: 'center', padding: '16px' }}>
        <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
          <label style={{ marginRight: '4px', fontWeight: 500 }}>Период:</label>
          {HIST_RANGES.map(r => (
            <button key={r.value} onClick={() => setRange(r.value)} style={btnStyle(range === r.value)}>
              {r.label}
            </button>
          ))}
        </div>
        {overview && (
          <div style={{ alignSelf: 'center', color: '#666', fontSize: '14px' }}>
            Всего детекций: {overview.total}
          </div>
        )}
      </div>

      {/* Круговая диаграмма */}
      <div className="card">
        <h3>Распределение эмоций в процентах</h3>
        <div style={{ height: '350px' }}>
          <Pie data={buildPieData(overview)} options={pieOptions} />
        </div>
      </div>

      {/* Линейный график */}
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Динамика эмоций</h3>
        <div style={{ height: '400px' }}>
          {timeline?.labels.length
            ? <Line data={buildLineData(timeline)} options={lineOptions} />
            : <p style={{ textAlign: 'center', paddingTop: '60px', color: '#999' }}>Нет данных за выбранный период</p>
          }
        </div>
      </div>

      {/* Таблица по людям */}
      <div className="card">
        <h3>Процент эмоций по каждому человеку</h3>
        {persons.length > 0 ? (
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ background: '#f0f0f0', borderBottom: '2px solid #ddd' }}>
                <th style={{ padding: '12px', textAlign: 'left' }}>Имя</th>
                {EMOTION_COLS.map(e => (
                  <th key={e} style={{ padding: '12px', textAlign: 'center', color: EMOTION_COLORS[e] }}>
                    {e.charAt(0).toUpperCase() + e.slice(1)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {persons.map((p, idx) => (
                <tr key={p.id} style={{ borderBottom: '1px solid #eee', background: idx % 2 === 0 ? '#fafafa' : 'white' }}>
                  <td style={{ padding: '10px', fontWeight: 500 }}>{p.name}</td>
                  {EMOTION_COLS.map(e => (
                    <td key={e} style={{ padding: '10px', textAlign: 'center', color: EMOTION_COLORS[e] }}>
                      {p[e] as number}%
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p style={{ textAlign: 'center', color: '#888', padding: '20px' }}>
            Статистика по людям появится после добавления персон в разделе «Люди»
          </p>
        )}
      </div>
    </>
  );
}

// Оболочка: режим + общий селектор камеры

type Mode = 'live' | 'history';

export function Statistics() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState('');
  const [mode, setMode] = useState<Mode>('history');

  useEffect(() => {
    fetch('/api/cameras/').then(r => r.json()).then(setCameras).catch(() => {});
  }, []);

  return (
    <div>
      <h1 className="page-title">Статистика эмоций</h1>

      {/* Режим + камера */}
      <div className="card" style={{ display: 'flex', gap: '20px', flexWrap: 'wrap', alignItems: 'center', padding: '16px' }}>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button onClick={() => setMode('live')} style={btnStyle(mode === 'live')}>● Live</button>
          <button onClick={() => setMode('history')} style={btnStyle(mode === 'history')}>История</button>
        </div>
        <div>
          <label style={{ marginRight: '8px', fontWeight: 500 }}>Камера:</label>
          <select value={cameraId} onChange={e => setCameraId(e.target.value)}>
            <option value="">Все камеры</option>
            {cameras.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
        </div>
      </div>

      {mode === 'live'
        ? <LiveStats cameraId={cameraId} />
        : <HistoryStats cameraId={cameraId} />
      }
    </div>
  );
}
