import os
import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError(
        "OPENROUTER_API_KEY not found. Make sure it is set in your .env file "
        "(as OPENROUTER_API_KEY=your_key_here)."
    )


# Create embeddings model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

course_file = os.path.join(BASE_DIR, "course.txt")
print(f"Building vector database from {course_file} ...")
loader = TextLoader(course_file)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20,
    separators=["\n", ".", " "]
)
docs = splitter.split_documents(documents)

client = chromadb.Client()
db = Chroma.from_documents(
    docs,
    embedding,
    client=client
)

retriever = db.as_retriever(search_kwargs={"k": 4})

question = input("Ask your question: ")

results = retriever.invoke(question)

context = "\n".join([doc.page_content for doc in results])

print("\nRetrieved Context\n")
print(context)

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

prompt = f"""
Answer ONLY from the context.

Context:
{context}

Question:
{question}
"""

response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    max_tokens=300
)

print("\nAnswer\n")
print(response.choices[0].message.content)