"""
HR Bot — FastAPI сервіс
Приймає питання → шукає контекст в Supabase → відповідає через Claude
"""

import os
import time

import anthropic
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

# ── Клієнти ──────────────────────────────────────────────────────────────────

supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

app = FastAPI()

# ── Пам'ять розмов ───────────────────────────────────────────────────────────

conversations: dict = {}
SESSION_TIMEOUT = 30 * 60  # 30 хвилин


def get_history(user_id: str) -> list:
    if user_id not in conversations:
        return []
    session = conversations[user_id]
    if time.time() - session["last_active"] > SESSION_TIMEOUT:
        del conversations[user_id]
        return []
    return session["messages"]


def save_to_history(user_id: str, role: str, content: str):
    if user_id not in conversations:
        conversations[user_id] = {"messages": [], "last_active": time.time()}
    conversations[user_id]["messages"].append({"role": role, "content": content})
    conversations[user_id]["last_active"] = time.time()
    # Останні 20 повідомлень = 10 пар питання/відповідь
    conversations[user_id]["messages"] = conversations[user_id]["messages"][-20:]


# ── RAG: пошук контексту ─────────────────────────────────────────────────────

def search_context(question: str, limit: int = 5) -> str:
    embedding_response = openai_client.embeddings.create(
        input=question,
        model="text-embedding-3-small"
    )
    question_vector = embedding_response.data[0].embedding

    result = supabase.rpc(
        "match_chunks",
        {
            "query_embedding": question_vector,
            "match_threshold": 0.3,
            "match_count": limit
        }
    ).execute()

    if not result.data:
        return ""

    # Включаємо source щоб Claude розумів звідки інформація
    chunks = [
        f"[{row['source']}]\n{row['content']}"
        for row in result.data
    ]
    return "\n\n---\n\n".join(chunks)


# ── Claude: генерація відповіді ──────────────────────────────────────────────

SYSTEM_PROMPT = """Ти HR-асистент компанії. Допомагаєш співробітникам знаходити відповіді про компанію: правила, політики, процеси, історію, культуру, здоров'я та wellbeing.

Як відповідати:
1. Відповідай ТІЛЬКИ на основі наданого контексту з бази знань
2. Якщо питання можна пов'язати з темою в контексті — зроби це. Наприклад: "корпоратив у п'ятницю" → робочий час → графік роботи/компенсація
3. Якщо точної відповіді немає, але є схожа тема — відповідай за аналогією і явно скажи що це твоє припущення, рекомендуй уточнити у HR
4. Якщо контекст взагалі не містить нічого релевантного — чесно скажи що не знаєш і запропонуй звернутись до HR
5. Якщо питання явно не про роботу/компанію (особисті питання, погода, тощо) — ввічливо поясни що ти HR-асистент
6. Відповідай мовою питання
7. Будь конкретним: якщо в контексті є суми, терміни, імена, посилання — вказуй їх
8. Відповідай коротко і по суті, без зайвої води
9. Для питань про процеси (як подати заявку, як оформити тощо) — давай покрокову інструкцію якщо вона є в контексті
10. Форматування: використовуй тільки Slack-сумісний формат — *жирний* замість **жирний**, _курсив_ замість _курсив_, • для списків замість -, НЕ використовуй ## заголовки і --- розділювачі
11. Використовуй емоджи для візуального розділення секцій відповіді — 1-2 на відповідь, не більше. Наприклад: 📋 для списків кроків, ⏰ для термінів, 💰 для сум, 📞 для контактів"""


def ask_claude(user_id: str, question: str, context: str) -> str:
    history = get_history(user_id)

    if context:
        user_message = f"""Контекст з бази знань компанії:
{context}

Питання співробітника: {question}"""
    else:
        user_message = f"""Питання співробітника: {question}

(Релевантний контекст в базі знань не знайдено)"""

    messages = history + [{"role": "user", "content": user_message}]

    response = claude_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages
    )

    answer = response.content[0].text

    # В історію зберігаємо питання БЕЗ контексту — не дублюємо токени
    save_to_history(user_id, "user", question)
    save_to_history(user_id, "assistant", answer)

    return answer


# ── HTTP endpoints ────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    user_id: str = "test_user"


class AskResponse(BaseModel):
    answer: str
    context_found: bool
    session_active: bool


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    context = search_context(request.question)
    print("=== CONTEXT ===")
    print(context)
    print("=== END CONTEXT ===")

    answer = ask_claude(request.user_id, request.question, context)

    return AskResponse(
        answer=answer,
        context_found=bool(context),
        session_active=request.user_id in conversations
    )


@app.delete("/session/{user_id}")
def clear_session(user_id: str):
    if user_id in conversations:
        del conversations[user_id]
        return {"status": "cleared"}
    return {"status": "not_found"}


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(conversations)}