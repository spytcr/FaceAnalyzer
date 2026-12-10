import { BrowserRouter, Routes, Route, Link, Outlet } from 'react-router-dom';
import { Statistics } from './pages/Statistics';
import { Stream } from './pages/Stream';
import { Training } from './pages/Training';
import { Settings } from './pages/Settings';
import { Mirror } from './pages/Mirror';

function Layout() {
  return (
    <div className="app">
      <nav>
        <Link to="/">Статистика</Link>
        <Link to="/stream">Трансляция</Link>
        <Link to="/mirror">Зеркало мимики</Link>
        <Link to="/training">Люди</Link>
        <Link to="/settings">Настройки</Link>
      </nav>
      <main><Outlet /></main>
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/mirror" element={<Mirror />} />
        <Route element={<Layout />}>
          <Route path="/" element={<Statistics />} />
          <Route path="/stream" element={<Stream />} />
          <Route path="/training" element={<Training />} />
          <Route path="/settings" element={<Settings />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
