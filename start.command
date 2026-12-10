#!/bin/bash
# Запуск локального ИИ-помощника (macOS).
# Двойной клик по файлу откроет Terminal и поднимет Ollama + веб-чат.
cd "$(dirname "$0")" || exit 1

if ! curl -s -m 2 http://127.0.0.1:11434/api/tags > /dev/null; then
  echo "🚀 Запускаю Ollama-сервер..."
  nohup ollama serve > ollama.log 2>&1 &
  sleep 3
else
  echo "✅ Ollama-сервер уже работает"
fi

echo "🌐 Открываю http://localhost:8080"
open http://localhost:8080 2>/dev/null || true

echo "🧠 Запускаю RAG-помощника (Ctrl+C для остановки)"
exec .venv/bin/python rag_bot.py
