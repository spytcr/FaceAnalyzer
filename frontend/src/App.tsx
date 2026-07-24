import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { Statistics } from './pages/Statistics';
import { Stream } from './pages/Stream';
import { Training } from './pages/Training';
import { Settings } from './pages/Settings';

function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="app">
      <nav>
        <Link to="/">Статистика</Link>
        <Link to="/stream">Трансляция</Link>
        <Link to="/training">Люди</Link>
        <Link to="/settings">Настройки</Link>
      </nav>
      <main>{children}</main>
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Statistics />} />
          <Route path="/stream" element={<Stream />} />
          <Route path="/training" element={<Training />} />
          <Route path="/settings" element={<Settings />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
