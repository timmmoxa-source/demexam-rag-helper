"""
Локальный ИИ-помощник для демэкзамена: Ollama + Qwen2.5:1.5b + RAG (ChromaDB).
Адаптация инструкции ai_rag_tehnikum.html под macOS.

Запуск:
    .venv/bin/python rag_bot.py
Затем открыть http://localhost:8080
"""
import os
import html
import requests
from pathlib import Path

import chromadb
from flask import Flask, request, jsonify, render_template_string

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
DB_DIR = BASE_DIR / "chroma_db"

MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))


# ===== ШАГ 1: загрузка документов в ChromaDB =====
def load_knowledge_base():
    """Загружает все .txt из knowledge_base/ в локальную векторную БД."""
    KB_DIR.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    files = sorted(KB_DIR.glob("*.txt"))
    if not files:
        raise RuntimeError(f"В папке {KB_DIR} нет .txt файлов")

    name = "demexam_knowledge"
    # При изменении состава файлов пересоздаём коллекцию (без дублей id)
    existing = client.get_or_create_collection(name)
    if existing.count() != len(files):
        client.delete_collection(name)
        existing = client.create_collection(name)

    documents, ids = [], []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(text)
            ids.append(path.name)

    if existing.count() == 0:
        existing.add(documents=documents, ids=ids)

    print(f"✅ Загружено документов: {existing.count()} из {len(files)}")
    return existing


collection = load_knowledge_base()


# ===== ШАГ 2: поиск по базе знаний =====
def search_knowledge(question, n_results=2):
    """Возвращает (список фрагментов, список имен файлов-источников)."""
    results = collection.query(query_texts=[question], n_results=n_results)
    return results["documents"][0], results["ids"][0]


# ===== ШАГ 3: запрос к Ollama =====
def ask_ollama(question, context):
    prompt = f"""Ты — помощник студента на демэкзамене по специальности 09.02.13.
Отвечай ТОЛЬКО на русском языке, кратко, опираясь на контекст из билетов и методичек.
Если в контексте нет ответа — честно скажи "Не знаю".

ПРИМЕР.
КОНТЕКСТ: Git — система контроля версий, хранящая историю изменений проекта.
ВОПРОС СТУДЕНТА: Что такое Git?
ОТВЕТ: Git — это система контроля версий, которая хранит историю изменений проекта.
КОНЕЦ ПРИМЕРА.

КОНТЕКСТ:
{context}
ВОПРОС СТУДЕНТА: {question}
ОТВЕТ ПО-РУССКИ (даже если термин английский):"""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "⚠️ Ollama-сервер не запущен. Выполни: ollama serve"
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return f"⚠️ Модель {MODEL} не найдена. Выполни: ollama pull {MODEL}"
        return f"⚠️ Ошибка Ollama: {exc}"
    except requests.exceptions.Timeout:
        return "⚠️ ИИ не ответил вовремя. Попробуй ещё раз."
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Ошибка запроса: {exc}"


# ===== ШАГ 4: веб-интерфейс =====
app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ИИ-помощник демэкзамена 09.02.13</title>
<style>
  body { font-family: Arial, sans-serif; max-width: 900px; margin: 0 auto;
         padding: 20px; background: #f5f7fa; color: #2d3436; }
  h1 { color: #2c5364; }
  .sub { color: #636e72; margin-bottom: 15px; }
  .chat { border: 1px solid #dfe6e9; padding: 20px; height: 500px;
          overflow-y: auto; background: white; border-radius: 12px; }
  .msg { margin: 12px 0; padding: 12px 14px; border-radius: 12px; line-height: 1.5; }
  .user { background: #e3f2fd; margin-left: 60px; }
  .bot  { background: #f1f8e9; margin-right: 60px; }
  .sources { font-size: 0.85em; color: #666; margin-top: 8px; font-style: italic; }
  .row { display: flex; gap: 10px; margin-top: 15px; }
  input { flex: 1; padding: 12px; border-radius: 6px; border: 1px solid #ccc; font-size: 1em; }
  button { padding: 12px 22px; background: #2c5364; color: white; border: none;
           border-radius: 6px; cursor: pointer; font-size: 1em; }
  button:hover { background: #203a43; }
  button:disabled { background: #b2bec3; cursor: not-allowed; }
  .hint { font-size: 0.85em; color: #999; margin-top: 10px; }
</style>
</head>
<body>
  <h1>🤖 ИИ-помощник демэкзамена 09.02.13</h1>
  <p class="sub">Модель: __MODEL__ · База знаний: __NDOCS__ файлов · всё работает локально</p>
  <div class="chat" id="chat"></div>
  <div class="row">
    <input type="text" id="msg" placeholder="Например: Что такое RAG?"
           onkeydown="if(event.key==='Enter') send()">
    <button id="btn" onclick="send()">Отправить</button>
  </div>
  <p class="hint">Шпаргалка для быстрого повторения теории — код пишет студент сам.</p>

<script>
function esc(s) {
  const d = document.createElement('div');
  d.textContent = s == null ? '' : String(s);
  return d.innerHTML;
}
async function send() {
  const input = document.getElementById('msg');
  const chat = document.getElementById('chat');
  const btn = document.getElementById('btn');
  const text = input.value.trim();
  if (!text || btn.disabled) return;

  chat.innerHTML += '<div class="msg user"><b>👨‍🎓 Студент:</b> ' + esc(text) + '</div>';
  input.value = '';
  chat.scrollTop = chat.scrollHeight;
  btn.disabled = true;
  btn.textContent = '…';

  try {
    const resp = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text})
    });
    const data = await resp.json();
    let sources = '';
    if (data.sources && data.sources.length) {
      sources = '<div class="sources">📚 Источники: ' +
                data.sources.map(esc).join(', ') + '</div>';
    }
    chat.innerHTML += '<div class="msg bot"><b>🤖 ИИ:</b> ' +
                      esc(data.answer) + sources + '</div>';
  } catch (e) {
    chat.innerHTML += '<div class="msg bot"><b>🤖 ИИ:</b> Ошибка связи с сервером</div>';
  }
  chat.scrollTop = chat.scrollHeight;
  btn.disabled = false;
  btn.textContent = 'Отправить';
}
</script>
</body>
</html>
""".replace("__MODEL__", html.escape(MODEL)).replace(
    "__NDOCS__", str(collection.count()))


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/ask", methods=["POST"])
def ask():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify({"answer": "Введите вопрос.", "sources": []})
    if len(question) > 2000:
        question = question[:2000]

    # 1. ищем релевантные фрагменты в базе знаний
    docs, sources = search_knowledge(question, n_results=2)
    context = "\n\n".join(docs)

    # 2. отправляем вопрос + контекст в локальную модель
    answer = ask_ollama(question, context)
    return jsonify({"answer": answer, "sources": sources})


if __name__ == "__main__":
    print(f"Модель: {MODEL} | Документов в RAG: {collection.count()}")
    print("Откройте http://localhost:8080")
    app.run(host="0.0.0.0", port=8080)
