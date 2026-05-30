# Face Analyzer

Система для распознавания эмоций людей в видеопотоке в реальном времени:

- определяет эмоцию по лицу (свёрточная нейросеть);
- узнаёт людей в кадре (ArcFace-эмбеддинги);
- собирает статистику по людям, камерам и времени.

В итоге открывается веб-страница: подключаете камеру → видите, как на видео
подписываются эмоции, и одновременно ведётся статистика.

---

# Развёртывание — пошагово (Windows / macOS / Linux)

Инструкция написана так, что её можно пройти, **не будучи программистом**:
каждый шаг — это «поставить программу X» или «скопировать команду из README в
терминал». На всё уйдёт ~30–60 минут (большую часть займут скачивания).

Что в итоге будет установлено:
1. **Python** — на нём работает бэкенд (распознавание).
2. **Node.js** — на нём собирается фронтенд (веб-интерфейс).
3. **PostgreSQL с расширением pgvector** — база данных.
4. Сам проект Face Analyzer.

---

## Шаг 0. Открыть терминал

Все команды ниже вводят в **терминал**:

- **Windows:** нажать `Win` + `R`, ввести `powershell`, Enter. Откроется синее
  окно «Windows PowerShell» — это и есть терминал.
- **macOS:** нажать `Cmd` + `Space`, ввести `Terminal`, Enter.
- **Linux:** `Ctrl` + `Alt` + `T` или из меню приложений.

Если в инструкции написано «выполнить» — нужно вставить команду (одну строку
или блок) в это окно и нажать Enter.

---

## Шаг 1. Установить Python (≥3.10)

### Windows / macOS

1. Открыть [python.org/downloads](https://www.python.org/downloads/).
2. Нажать большую жёлтую кнопку «Download Python 3.x».
3. Запустить скачанный установщик.
4. **Важно на Windows:** на первом экране установщика поставить галочку
   **«Add Python to PATH»** в самом низу, потом «Install Now».
5. Проверить установку — в терминале выполнить:
   - Windows: `python --version`
   - macOS: `python3 --version`

   Должно вывестись что-то вроде `Python 3.12.3`.

### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 --version
```

---

## Шаг 2. Установить Node.js (≥18)

### Windows / macOS

1. Открыть [nodejs.org](https://nodejs.org/).
2. Слева большая зелёная кнопка с надписью **LTS** — нажать на неё.
3. Запустить установщик, нажимать «Next/Далее».
4. Проверить — в **новом** окне терминала:
   ```
   node --version
   ```
   Должно вывестись что-то вроде `v20.11.1`.

### Linux

```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
node --version
```

---

## Шаг 3. Поставить базу данных (PostgreSQL + pgvector)

Это самая капризная часть, поэтому даю **три варианта** — выберите тот, что
вам ближе. Если сомневаетесь, берите **Вариант A** — он одинаково работает на
Windows, macOS и Linux.

### Вариант A: один контейнер в Docker (рекомендуется, работает везде)

1. Установить Docker Desktop:
   [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/).
   Запустить (на Windows/macOS — это значок-кит в системном трее).
2. В терминале выполнить **одну команду**:
   ```bash
   docker run -d --name face-pg --restart unless-stopped \
       -p 5432:5432 \
       -e POSTGRES_PASSWORD=postgres \
       -e POSTGRES_DB=emotion_db \
       pgvector/pgvector:pg16
   ```
   Эта команда скачает образ Postgres со встроенным pgvector и запустит
   контейнер с базой `emotion_db`. Дальше Docker будет автоматически поднимать
   её при запуске Docker Desktop — больше ничего делать не нужно.
3. Включить расширение `vector` в созданной базе:
   ```bash
   docker exec face-pg psql -U postgres -d emotion_db -c "CREATE EXTENSION vector;"
   ```

> Никаких compose-файлов и других контейнеров — только один, и тот для базы.
> Сам Face Analyzer пойдёт ниже нативно через Python/Node.

### Вариант B: Postgres.app (только macOS, без Docker)

1. Скачать [Postgres.app](https://postgresapp.com/).
2. Распаковать, перетащить в `Applications`, запустить.
3. В окне Postgres.app нажать «Initialize».
4. В терминале:
   ```bash
   /Applications/Postgres.app/Contents/Versions/latest/bin/createdb emotion_db
   /Applications/Postgres.app/Contents/Versions/latest/bin/psql emotion_db -c "CREATE EXTENSION vector;"
   ```

### Вариант C: apt (только Linux, без Docker)

```bash
# Подключаем репозиторий PGDG (там pgvector в комплекте)
sudo apt install -y curl ca-certificates lsb-release
sudo install -d /usr/share/postgresql-common/pgdg
sudo curl -fsSLo /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
    https://www.postgresql.org/media/keys/ACCC4CF8.asc
sudo sh -c 'echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" > /etc/apt/sources.list.d/pgdg.list'
sudo apt update
sudo apt install -y postgresql-16 postgresql-16-pgvector

# Создаём базу и пользователя
sudo -u postgres psql -c "ALTER USER postgres WITH PASSWORD 'postgres';"
sudo -u postgres createdb emotion_db
sudo -u postgres psql -d emotion_db -c "CREATE EXTENSION vector;"
```

---

## Шаг 4. Скачать проект

В терминале:

```bash
git clone <repo-url>
cd face-analyzer
```

Если Git не установлен — на странице проекта в GitHub нажать зелёную кнопку
«Code» → «Download ZIP», распаковать архив. Дальше зайти в распакованную папку
в терминале командой `cd <путь-к-папке>`.

---

## Шаг 5. Запустить backend

В терминале, находясь в папке `face-analyzer`:

```bash
cd backend
```

**Создать виртуальное окружение Python** (изолированная папка с зависимостями
проекта, чтобы они не мешали системному Python):

- Windows:
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  ```
- macOS / Linux:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

После активации в начале строки терминала появится `(.venv)` — это значит,
что вы работаете внутри окружения.

**Установить зависимости** (5–15 минут, качается ~500 МБ):

```bash
pip install --upgrade pip
pip install --timeout 600 --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install --timeout 600 -r requirements.txt
```

(`--timeout 600` страхует от обрывов на больших пакетах.)

**Запустить backend:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Первый запуск ещё займёт 1–3 минуты — InsightFace докачает свою модель
`buffalo_l` (~250 МБ). Когда увидите строчку **`Application startup complete.`**,
бэкенд готов.

Проверить — открыть в браузере [http://localhost:8000/api/health](http://localhost:8000/api/health),
должно показать `{"status":"ok"}`.

> **Это окно терминала нужно держать открытым** — оно и есть запущенный
> бэкенд. Закрытие = остановка.

---

## Шаг 6. Запустить frontend

Открыть **второй терминал** (первый с бэкендом не закрывать). Зайти в проект:

```bash
cd face-analyzer/frontend
```

**Установить зависимости** (один раз, ~2 минуты):

```bash
npm install
```

**Запустить frontend:**

```bash
npm run dev
```

В терминале появится:

```
  ➜  Local:   http://localhost:5173/
```

Открыть [http://localhost:5173](http://localhost:5173) в браузере — увидите
страницу «Статистика эмоций».

---

## Шаг 7. Добавить камеру

В UI зайти в «Настройки → Камеры».

- **IP-камера / RTSP-камера в локальной сети** — самый простой путь. Адрес
  выглядит как `rtsp://user:password@192.168.1.50:554/...` (точный путь — в
  документации к вашей камере). Просто добавьте, сохраните, переключитесь на
  «Трансляция».
- **Встроенная камера ноутбука** — компьютер по умолчанию не отдаёт её по сети,
  поэтому её нужно «опубликовать». Проще всего через **VLC**:
  1. Установить VLC, если ещё нет: [videolan.org](https://www.videolan.org/).
  2. Открыть VLC → **Медиа → Поток** (на Mac: **Файл → Открыть устройство захвата**).
  3. Выбрать встроенную камеру.
  4. В мастере вывода выбрать **RTSP**, порт `8554`, путь `/cam0`.
  5. В Face Analyzer добавить камеру с URL `rtsp://localhost:8554/cam0`.

---

## Что дальше

- **«Люди → Добавить нового»** — загрузите 1–3 фото себя (или коллег), чтобы
  система подписывала имена под лицами.
- **«Статистика»** — два режима: «Live» (что прямо сейчас в кадре) и «История»
  (распределение и динамика за выбранный период).
- **«Люди → Дообучение»** — система сама собирает кадры людей, которых ещё не
  знает, и копит их как «безымянных». Можно дать им имя или слить с уже
  заведённым человеком, плюс выбрать какие фото идут в эмбеддинг.

---

## Если что-то пошло не так

| Симптом | Что делать |
|---------|------------|
| `python: command not found` | На Windows — переустановить Python с галочкой «Add to PATH». На Mac/Linux — использовать `python3` вместо `python`. |
| `node: command not found` | Закройте и откройте терминал заново — после установки Node путь обновляется только в новых окнах. |
| Бэк падает с `could not connect to server` | Не запущена база. **Docker:** `docker start face-pg`. **Postgres.app:** запустить и нажать Start. **Linux:** `sudo systemctl start postgresql`. |
| Бэк падает с `extension "vector" does not exist` | Не включили pgvector в базе. **Docker:** `docker exec face-pg psql -U postgres -d emotion_db -c "CREATE EXTENSION vector;"`. Аналогично для Postgres.app/apt. |
| `pip install` обрывается на `ReadTimeoutError` | Сеть подмаргивает. Повторить ту же команду — pip продолжит. Можно поднять таймаут: `pip install --timeout 600 -r requirements.txt`. |
| Браузер показывает «не удалось подключиться» к `localhost:5173` | Frontend не запущен. Проверьте второй терминал — там должна быть строка `Local: http://localhost:5173/`. |
| Эмоции распознаются неточно | Модель обучена на западном датасете AffectNet — на восточно-европейской аудитории слабее. Загрузите несколько фото каждого человека через «Люди → Добавить нового» и проставьте галочки «в эмбеддинг» — узнавание именованных людей сильно стабильнее. |

---

## Как остановить и удалить

**Остановить временно:**

- В терминалах backend и frontend нажать `Ctrl + C` (на Mac тоже `Ctrl`, не `Cmd`).
- Базу:
  - Docker: `docker stop face-pg`
  - Postgres.app: «Stop» в окне
  - Linux: `sudo systemctl stop postgresql`

**Удалить совсем:**

1. Папку `face-analyzer` — просто удалить.
2. Базу:
   - Docker: `docker rm -v face-pg`
   - Postgres.app: «Stop» + перетащить .app в корзину
3. (Опционально) деинсталлировать Python, Node, Docker через «Программы и
   компоненты» / «Applications».

---

## Технические подробности (для разработчиков)

- **Backend:** FastAPI + PyTorch + InsightFace + SQLAlchemy(asyncpg/psycopg2) +
  pgvector. Точка входа — `backend/app/main.py`.
- **Frontend:** React + Vite + TypeScript + Chart.js. Точка входа —
  `frontend/src/main.tsx`. В деве — `npm run dev`, для прода — `npm run build`,
  раздавать `dist/` любым статик-сервером с reverse-proxy на `:8000/api/`.
- **Чекпоинт модели эмоций** — `backend/emotion_cnn_v3_best (5).pth` (~60 МБ),
  лежит в репо.
- **Модель InsightFace** `buffalo_l` (~250 МБ) докачивается автоматически в
  `~/.insightface/` при первом запуске.
- Конфиг бэка — переменные окружения (см. `backend/.env.example`). Дефолты
  расчитаны на Postgres на `localhost:5432` с пользователем `postgres` /
  паролем `postgres` / базой `emotion_db` — ровно то, что ставит Шаг 3 во всех
  трёх вариантах.
