"""
Holy Team Bot — Slack listener
Слухає DM повідомлення → пересилає в main.py → відповідає юзеру
"""

import os
import requests
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from dotenv import load_dotenv

load_dotenv()

# Bolt App — основний об'єкт який керує з'єднанням зі Slack
# signing_secret — перевіряє що запити справді від Slack
# token — від імені якого бота відправляємо повідомлення
app = App(
    signing_secret=os.environ["SLACK_SIGNING_SECRET"],
    token=os.environ["SLACK_BOT_TOKEN"]
)

# URL нашого FastAPI сервера
# Локально — localhost, на Railway буде інший URL
API_URL = os.getenv("API_URL", "http://localhost:8000/ask")


@app.event("message")
def handle_dm(event, say):
    """
    Спрацьовує коли юзер надсилає повідомлення боту в DM.
    event — містить текст, user_id, channel тощо
    say — функція щоб відповісти в той самий канал
    """
    # Ігноруємо повідомлення від ботів (включно з самим собою)
    # Без цього бот може зациклитись відповідаючи сам собі
    if event.get("bot_id"):
        return

    user_id = event.get("user")
    text = event.get("text", "").strip()

    if not text:
        return

    # Показуємо що бот "друкує" поки думає
    say("⏳ Шукаю відповідь...")

    try:
        response = requests.post(
            API_URL,
            json={"question": text, "user_id": user_id},
            timeout=30
        )
        response.raise_for_status()
        answer = response.json()["answer"]
    except requests.Timeout:
        answer = "⏱ Не встиг отримати відповідь. Спробуй ще раз."
    except Exception as e:
        print(f"API error: {e}")
        answer = "😔 Щось пішло не так. Спробуй пізніше або звернись до HR напряму."

    say(answer)


if __name__ == "__main__":
    print("🤖 Holy Team Bot запущено")
    # SocketModeHandler підтримує постійне WebSocket з'єднання зі Slack
    # SLACK_APP_TOKEN (xapp-) використовується саме тут — для Socket Mode
    handler = SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"])
    handler.start()