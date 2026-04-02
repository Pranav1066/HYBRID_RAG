from dotenv import load_dotenv
from google import genai
load_dotenv()
client = genai.Client()

def generate_answer(query, context_chunks):
    context = "\n".join(context_chunks)

    prompt = f"""
    Answer the question using ONLY the context below.
    If the answer is spread across multiple context chunks, combine those facts into one direct answer.
    If the context does not contain enough information to answer, say "I don't know."

    Context:
    {context}

    Question:
    {query}
    """
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite-preview",
        contents=prompt
    )
    return response.text
