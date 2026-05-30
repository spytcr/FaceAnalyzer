import { useState, useEffect, useCallback, type CSSProperties } from 'react';

interface PersonSummary {
  id: number;
  name: string | null;
  is_named: boolean;
  photo_count: number;
  active_count: number;
  preview_url: string | null;
}

interface Photo {
  id: number;
  image_url: string;
  source: 'captured' | 'uploaded';
  is_active: boolean;
  quality: number | null;
  det_score: number | null;
  sharpness: number | null;
  frontality: number | null;
  face_px: number | null;
}

const displayName = (p: { id: number; name: string | null }) =>
  p.name ?? `Неизвестный #${p.id}`;

const fmt = (v: number | null, digits = 2) => (v == null ? '—' : v.toFixed(digits));

function btnStyle(bg: string): CSSProperties {
  return { background: bg, color: 'white', border: 'none', borderRadius: '6px', padding: '6px 12px', cursor: 'pointer' };
}

// ─── Вкладка 1: добавление нового человека ────────────────────────────────────

function AddPersonForm({ onAdded }: { onAdded: () => void }) {
  const [username, setUsername] = useState('');
  const [photos, setPhotos] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);

  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) setPhotos(prev => [...prev, ...Array.from(e.target.files!)]);
  };

  const removePhoto = (idx: number) => setPhotos(photos.filter((_, i) => i !== idx));

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!username.trim()) { alert('Введите имя'); return; }

    const formData = new FormData();
    formData.append('username', username);
    photos.forEach(p => formData.append('photos', p));

    setLoading(true);
    try {
      const res = await fetch('/api/persons/', { method: 'POST', body: formData });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      alert(`Пользователь «${data.name}» добавлен`);
      setUsername('');
      setPhotos([]);
      onAdded();
    } catch (err) {
      alert(`Ошибка: ${err}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <form onSubmit={handleSubmit}>
      <div style={{ marginBottom: '20px' }}>
        <label style={{ display: 'block', marginBottom: '8px', fontWeight: 500 }}>
          Имя пользователя:
        </label>
        <input
          type="text" value={username}
          onChange={e => setUsername(e.target.value)}
          placeholder="Введите имя"
          style={{ width: '100%', maxWidth: '300px' }}
          required
        />
      </div>

      <div style={{ marginBottom: '20px' }}>
        <label style={{ display: 'block', marginBottom: '8px', fontWeight: 500 }}>
          Фотографии (лицо крупным планом):
        </label>
        <input type="file" accept="image/*" multiple onChange={handlePhotoUpload} />
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginTop: '10px' }}>
          {photos.map((photo, idx) => (
            <div key={idx} style={{ position: 'relative' }}>
              <img
                src={URL.createObjectURL(photo)} alt=""
                style={{ width: '100px', height: '100px', objectFit: 'cover', borderRadius: '8px' }}
              />
              <button
                type="button" onClick={() => removePhoto(idx)}
                style={{
                  position: 'absolute', top: '-8px', right: '-8px',
                  background: '#e74c3c', borderRadius: '50%', width: '24px', height: '24px',
                  padding: 0, fontSize: '12px', color: 'white', border: 'none', cursor: 'pointer',
                }}
              >✕</button>
            </div>
          ))}
        </div>
      </div>

      <button type="submit" disabled={loading} style={btnStyle('#2196F3')}>
        {loading ? 'Сохранение…' : 'Добавить человека'}
      </button>
    </form>
  );
}

// ─── Карточка фото ────────────────────────────────────────────────────────────

function PhotoCard({
  photo, checked, onToggle, onDelete,
}: { photo: Photo; checked: boolean; onToggle: () => void; onDelete: () => void }) {
  const q = photo.quality ?? 0;
  const border = photo.quality == null ? '#ddd' : q >= 0.6 ? '#27ae60' : q >= 0.4 ? '#f39c12' : '#e74c3c';
  const dim = photo.quality != null && q < 0.4;

  return (
    <div style={{
      border: `2px solid ${border}`, borderRadius: '8px', padding: '8px',
      width: '180px', background: 'white', opacity: dim ? 0.6 : 1,
    }}>
      <img src={photo.image_url} alt="" style={{ width: '100%', height: '140px', objectFit: 'cover', borderRadius: '4px' }} />
      <div style={{ fontSize: '12px', color: '#555', margin: '6px 0', lineHeight: 1.5 }}>
        <div><b>скор:</b> {fmt(photo.quality)} {photo.source === 'uploaded' && <span style={{ color: '#2196F3' }}>· загружено</span>}</div>
        <div>резкость: {fmt(photo.sharpness, 0)} · фронт.: {fmt(photo.frontality)}</div>
        <div>размер: {photo.face_px ?? '—'}px · det: {fmt(photo.det_score)}</div>
      </div>
      <label style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '13px', cursor: 'pointer' }}>
        <input type="checkbox" checked={checked} onChange={onToggle} />
        в эмбеддинг
      </label>
      <button onClick={onDelete} style={{ ...btnStyle('#e74c3c'), width: '100%', marginTop: '6px', padding: '4px' }}>
        Удалить
      </button>
    </div>
  );
}

// ─── Детали человека ──────────────────────────────────────────────────────────

function PersonDetail({
  person, people, onChanged,
}: { person: PersonSummary; people: PersonSummary[]; onChanged: () => void }) {
  // Компонент перемонтируется по key={person.id}, поэтому начальные значения
  // берём прямо в инициализаторах — без синхронизации prop→state в эффекте.
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [activeIds, setActiveIds] = useState<Set<number>>(new Set());
  const [dirty, setDirty] = useState(false);
  const [nameInput, setNameInput] = useState(person.name ?? '');
  const [mergeTarget, setMergeTarget] = useState('');

  const loadPhotos = useCallback(() => {
    fetch(`/api/persons/${person.id}/photos`)
      .then(r => r.json())
      .then((ph: Photo[]) => {
        setPhotos(ph);
        setActiveIds(new Set(ph.filter(p => p.is_active).map(p => p.id)));
        setDirty(false);
      })
      .catch(() => {});
  }, [person.id]);

  useEffect(() => { loadPhotos(); }, [loadPhotos]);

  const toggle = (id: number) => {
    setActiveIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
    setDirty(true);
  };

  const saveActive = async () => {
    await fetch(`/api/persons/${person.id}/photos/active`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active_ids: [...activeIds] }),
    });
    setDirty(false);
    onChanged();
  };

  const deletePhoto = async (id: number) => {
    await fetch(`/api/persons/${person.id}/photos/${id}`, { method: 'DELETE' });
    loadPhotos();
    onChanged();
  };

  const showErrorIfBad = async (res: Response, action: string): Promise<boolean> => {
    if (res.ok) return true;
    const text = await res.text().catch(() => '');
    alert(`Не удалось ${action} (HTTP ${res.status}):\n${text.slice(0, 500)}`);
    return false;
  };

  const uploadPhotos = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files?.length) return;
    const fd = new FormData();
    Array.from(e.target.files).forEach(f => fd.append('photos', f));
    const res = await fetch(`/api/persons/${person.id}/photos`, { method: 'POST', body: fd });
    e.target.value = '';
    if (!(await showErrorIfBad(res, 'загрузить фото'))) return;
    loadPhotos();
    onChanged();
  };

  const rename = async () => {
    if (!nameInput.trim()) return;
    const res = await fetch(`/api/persons/${person.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: nameInput.trim() }),
    });
    if (!(await showErrorIfBad(res, 'переименовать'))) return;
    onChanged();
  };

  const merge = async () => {
    if (!mergeTarget) return;
    if (!confirm('Слить этого человека в выбранного? Фото и детекции перенесутся.')) return;
    const res = await fetch(`/api/persons/${person.id}/merge?into=${mergeTarget}`, { method: 'POST' });
    if (!(await showErrorIfBad(res, 'слить кластеры'))) return;
    onChanged();
  };

  const removePerson = async () => {
    if (!confirm('Удалить человека со всеми фото?')) return;
    await fetch(`/api/persons/${person.id}`, { method: 'DELETE' });
    onChanged();
  };

  return (
    <div>
      <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap', marginBottom: '12px' }}>
        <input
          value={nameInput} onChange={e => setNameInput(e.target.value)}
          placeholder={person.is_named ? 'Имя' : 'Дать имя кластеру'} style={{ minWidth: '200px' }}
        />
        <button onClick={rename} style={btnStyle('#2196F3')}>
          {person.is_named ? 'Переименовать' : 'Назвать'}
        </button>
        <label style={{ ...btnStyle('#27ae60'), display: 'inline-block' }}>
          Догрузить фото
          <input type="file" accept="image/*" multiple onChange={uploadPhotos} style={{ display: 'none' }} />
        </label>
        <select value={mergeTarget} onChange={e => setMergeTarget(e.target.value)}>
          <option value="">— слить в… —</option>
          {people.filter(p => p.id !== person.id).map(p => (
            <option key={p.id} value={p.id}>{displayName(p)}</option>
          ))}
        </select>
        <button onClick={merge} disabled={!mergeTarget} style={btnStyle('#8e44ad')}>Слить</button>
        <button onClick={removePerson} style={btnStyle('#c0392b')}>Удалить человека</button>
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
        <span style={{ color: '#666', fontSize: '14px' }}>
          Активных в эмбеддинге: {activeIds.size} из {photos.length}
        </span>
        <button onClick={saveActive} disabled={!dirty} style={btnStyle(dirty ? '#2196F3' : '#bbb')}>
          Сохранить выбор
        </button>
      </div>

      {photos.length === 0 ? (
        <p style={{ color: '#888', padding: '20px' }}>Фотографий пока нет — догрузите с диска.</p>
      ) : (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '14px' }}>
          {photos.map(p => (
            <PhotoCard
              key={p.id} photo={p} checked={activeIds.has(p.id)}
              onToggle={() => toggle(p.id)} onDelete={() => deletePhoto(p.id)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

// ─── Список людей ─────────────────────────────────────────────────────────────

function PersonRow({
  person, selected, onClick,
}: { person: PersonSummary; selected: boolean; onClick: () => void }) {
  return (
    <div onClick={onClick} style={{
      display: 'flex', alignItems: 'center', gap: '10px', padding: '8px',
      borderRadius: '8px', cursor: 'pointer',
      background: selected ? '#e3f2fd' : 'transparent',
    }}>
      {person.preview_url
        ? <img src={person.preview_url} alt="" style={{ width: '44px', height: '44px', objectFit: 'cover', borderRadius: '50%' }} />
        : <div style={{ width: '44px', height: '44px', borderRadius: '50%', background: '#ddd' }} />}
      <div>
        <div style={{ fontWeight: 500 }}>{displayName(person)}</div>
        <div style={{ fontSize: '12px', color: '#888' }}>
          {person.photo_count} фото · {person.active_count} активн.
        </div>
      </div>
    </div>
  );
}

// ─── Вкладка 2: дообучение (библиотека людей) ─────────────────────────────────

function Library() {
  const [people, setPeople] = useState<PersonSummary[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const reload = useCallback(() => {
    fetch('/api/persons/?group=all')
      .then(r => r.json())
      .then((list: PersonSummary[]) => setPeople(list))
      .catch(() => {});
  }, []);

  useEffect(() => { reload(); }, [reload]);

  const named = people.filter(p => p.is_named);
  const unknown = people.filter(p => !p.is_named);
  const selected = people.find(p => p.id === selectedId) ?? null;

  return (
    <div style={{ display: 'flex', gap: '16px', alignItems: 'flex-start' }}>
      <div className="card" style={{ width: '280px', flexShrink: 0, maxHeight: '70vh', overflowY: 'auto' }}>
        <h4 style={{ margin: '0 0 8px' }}>Известные ({named.length})</h4>
        {named.map(p => (
          <PersonRow key={p.id} person={p} selected={p.id === selectedId} onClick={() => setSelectedId(p.id)} />
        ))}
        <h4 style={{ margin: '16px 0 8px' }}>Неизвестные ({unknown.length})</h4>
        {unknown.map(p => (
          <PersonRow key={p.id} person={p} selected={p.id === selectedId} onClick={() => setSelectedId(p.id)} />
        ))}
        {people.length === 0 && <p style={{ color: '#888' }}>Пока никого нет</p>}
      </div>

      <div className="card" style={{ flex: 1 }}>
        {selected
          ? <PersonDetail key={selected.id} person={selected} people={people} onChanged={reload} />
          : <p style={{ color: '#888', padding: '20px' }}>Выберите человека слева</p>
        }
      </div>
    </div>
  );
}

// ─── Главный компонент ────────────────────────────────────────────────────────

export function Training() {
  const [tab, setTab] = useState<'add' | 'library'>('add');

  return (
    <div>
      <h1 className="page-title">Люди</h1>

      <div className="tabs">
        <button className={tab === 'add' ? 'active' : ''} onClick={() => setTab('add')}>
          Добавить нового
        </button>
        <button className={tab === 'library' ? 'active' : ''} onClick={() => setTab('library')}>
          Дообучение
        </button>
      </div>

      {tab === 'add'
        ? <div className="card"><AddPersonForm onAdded={() => setTab('library')} /></div>
        : <Library />
      }
    </div>
  );
}
