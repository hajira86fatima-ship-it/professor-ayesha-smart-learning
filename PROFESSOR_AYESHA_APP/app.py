
import os
import json
import numpy as np
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer
from google import genai
from ddgs import DDGS

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "gemini-3.5-flash-lite"

# Secure API key: configure GEMINI_API_KEY in hosting Secrets
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Please configure GEMINI_API_KEY in hosting Secrets.")

client = genai.Client(api_key=api_key)

# Load saved knowledge base
index_path = os.path.join(BASE_DIR, "professor_ayesha_new.faiss")
metadata_path = os.path.join(BASE_DIR, "professor_ayesha_new_metadata.json")
image_path = os.path.join(BASE_DIR, "professor_ayesha_dashboard.png")

main_index = faiss.read_index(index_path)

with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Create subject-specific indexes from the saved vectors
all_vectors = main_index.reconstruct_n(0, main_index.ntotal)

subject_names = {
    "Virtual Reality": "Virtual Reality",
    "IoT": "Internet of Things",
    "Deep Learning": "Deep Learning"
}

subject_indexes = {}
subject_metadata = {}

for display_name, metadata_name in subject_names.items():
    positions = [
        i for i, item in enumerate(metadata)
        if item.get("subject") == metadata_name
    ]

    if positions:
        vectors = np.asarray(all_vectors[positions], dtype="float32")
        sub_index = faiss.IndexFlatIP(vectors.shape[1])
        sub_index.add(vectors)

        subject_indexes[display_name] = sub_index
        subject_metadata[display_name] = [metadata[i] for i in positions]


def ask_pdf(question, subject, top_k=5):
    if subject not in subject_indexes:
        return "Please select a valid subject."

    query_vector = embedding_model.encode(
        [question], normalize_embeddings=True
    )
    query_vector = np.asarray(query_vector, dtype="float32")

    scores, indices = subject_indexes[subject].search(query_vector, top_k)

    context_parts = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        item = subject_metadata[subject][idx]
        context_parts.append(
            f"PDF: {item.get('filename', 'Unknown PDF')}\n"
            f"Page: {item.get('page_number', 'Unknown')}\n"
            f"Content: {item.get('text', '')}"
        )

    if not context_parts:
        return "The selected professor-approved material does not contain enough information."

    prompt = f"""
You are Professor Ayesha, an academic AI teaching assistant.
Subject: {subject}
Question: {question}

Use only these professor-approved PDF excerpts:
{chr(10).join(context_parts)}

Explain in simple academic English.
Cite only filenames and page numbers shown in the excerpts.
Do not invent facts or citations.
If the excerpts are insufficient, say so clearly.
"""
    response = client.models.generate_content(
        model=MODEL_NAME, contents=prompt
    )
    return "**Source: Professor-approved PDFs**\n\n" + response.text


def ask_web(question):
    results = DDGS().text(question, max_results=5)
    if not results:
        return "No web search results were found."

    web_context = "\n\n".join(
        f"Title: {item.get('title', '')}\n"
        f"URL: {item.get('href', '')}\n"
        f"Information: {item.get('body', '')}"
        for item in results
    )

    prompt = f"""
Answer in simple English using these web search results.
Question: {question}
Search results:
{web_context}

Clearly say when the results are insufficient.
Include the source URLs supplied above.
Do not invent facts or sources.
"""
    response = client.models.generate_content(
        model=MODEL_NAME, contents=prompt
    )
    return "**Source: Web Search — Outside professor-approved syllabus**\n\n" + response.text


def student_chat(message, history, subject):
    if not message or not message.strip():
        return "Please enter a question."

    current_words = [
        "current", "latest", "today", "news", "weather",
        "prime minister", "president", "price today"
    ]

    if subject == "General Knowledge (Web Search)" or any(
        word in message.lower() for word in current_words
    ):
        return ask_web(message)

    return ask_pdf(message, subject)


# User interface
with gr.Blocks(
    title="Professor Ayesha AI Teaching Assistant",
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="amber"
    )
) as demo:

    gr.Markdown(
        """
        # Professor Ayesha AI Teaching Assistant
        ### Your smart learning companion for VR, IoT and Deep Learning
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            if os.path.exists(image_path):
                gr.Image(
                    value=image_path,
                    label="Meet Professor Ayesha",
                    show_download_button=False,
                    interactive=False
                )
            gr.Markdown(
                "**Hello! I'm Professor Ayesha.** "
                "Let's learn something new today!"
            )

        with gr.Column(scale=2):
            subject = gr.Dropdown(
                choices=[
                    "Virtual Reality",
                    "IoT",
                    "Deep Learning",
                    "General Knowledge (Web Search)"
                ],
                value="Virtual Reality",
                label="Choose your subject"
            )

            gr.ChatInterface(
                fn=student_chat,
                additional_inputs=[subject],
                type="messages",
                chatbot=gr.Chatbot(
                    height=430,
                    placeholder="Ask Professor Ayesha a question..."
                )
            )

    gr.Markdown(
        "### Learn • Explore • Practice\n"
        "Answers from professor-approved PDFs or clearly labelled web search."
    )


if __name__ == "__main__":
    demo.launch()
