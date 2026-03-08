import os
import time
from dotenv import load_dotenv
import requests
from openai import OpenAI
from supabase import create_client

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CODA_API_KEY = os.getenv("CODA_API_KEY")
CODA_DOC_ID = os.getenv("CODA_DOC_ID")
HEADERS = {"Authorization": f"Bearer {CODA_API_KEY}"}
CACHE_DIR = "coda_cache"


def fetch_page_text(page: dict) -> str | None:
    page_id = page["id"]
    export_url = f"https://coda.io/apis/v1/docs/{CODA_DOC_ID}/pages/{page_id}/export"
    export_data = requests.post(export_url, headers=HEADERS, json={"outputFormat": "markdown"}).json()
    poll_url = export_data.get("href")
    if not poll_url:
        return None
    for _ in range(15):
        status = requests.get(poll_url, headers=HEADERS).json()
        if status.get("status") == "complete":
            return requests.get(status["downloadLink"]).content.decode("utf-8")
        time.sleep(3)
    return None


def load_page(page: dict) -> str | None:
    """Завантажує сторінку з кешу або з Coda API"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{page['id']}.md")

    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return f.read()

    text = fetch_page_text(page)
    if text:
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def fetch_pages() -> list[dict]:
    url = f"https://coda.io/apis/v1/docs/{CODA_DOC_ID}/pages?limit=100"
    items = requests.get(url, headers=HEADERS).json().get("items", [])
    return [p for p in items if not p.get("isEffectivelyHidden")]


def split_chunks(text: str) -> list[str]:
    def hard_split(t: str, max_chars: int = 3000) -> list[str]:
        if len(t) <= max_chars:
            return [t]
        return [t[i:i + max_chars] for i in range(0, len(t), max_chars)]

    paragraphs = []
    for p in text.split("\n\n"):
        p = p.strip()
        if p:
            paragraphs.extend(hard_split(p))

    chunks, current, current_len = [], [], 0
    for para in paragraphs:
        para_len = len(para.split())
        if current_len + para_len > 300 and current:
            chunks.append("\n\n".join(current))
            current = current[-1:]
            current_len = len(current[0].split())
        current.append(para)
        current_len += para_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    all_embeddings = []
    for i in range(0, len(texts), 20):
        batch = texts[i:i + 20]
        response = openai.embeddings.create(model="text-embedding-3-small", input=batch)
        all_embeddings.extend([item.embedding for item in response.data])
        print(f"  embeddings: {min(i + 20, len(texts))}/{len(texts)}")
    return all_embeddings


def index_page(page: dict) -> int:
    """Індексує одну сторінку. Повертає кількість збережених чанків."""
    source = f"coda/{page['name']}"

    text = load_page(page)
    if not text or not text.strip():
        print(f"  ⚠️  Пропускаємо (порожня): {page['name']}")
        return 0

    chunks = split_chunks(text)
    embeddings = embed(chunks)

    # Видаляємо старі чанки тільки цієї сторінки
    supabase.table("chunks").delete().eq("source", source).execute()

    rows = [
        {"content": chunk, "source": source, "embedding": embedding}
        for chunk, embedding in zip(chunks, embeddings)
    ]
    supabase.table("chunks").insert(rows).execute()
    return len(rows)


def index():
    print("📋 Отримуємо список сторінок...")
    pages = fetch_pages()
    print(f"✅ Знайдено сторінок: {len(pages)}")

    total = 0
    for i, page in enumerate(pages):
        print(f"\n📄 [{i+1}/{len(pages)}] {page['name']}")
        count = index_page(page)
        total += count
        if count:
            print(f"  ✅ Збережено {count} чанків")

    print(f"\n🎉 Готово! Всього збережено {total} чанків з {len(pages)} сторінок")


if __name__ == "__main__":
    index()