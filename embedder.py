from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

def get_embeddings(texts, batch_size=100):
    if not texts:
        return []

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=batch
        )

        for item in response.embeddings:
            all_embeddings.append(item.values)

    return all_embeddings
