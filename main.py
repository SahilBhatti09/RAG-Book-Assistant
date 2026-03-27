import os
from dotenv import load_dotenv

load_dotenv()

if not os.path.isdir("chroma_db"):
    print(
        "No `chroma_db` folder found. Run `streamlit run app.py`, upload a PDF, "
        "and click **Create Vector Database** first, then try again."
    )
    raise SystemExit(1)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# Embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector DB
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# Retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# LLM
llm = ChatMistralAI(model="mistral-small-2506")

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context,
say "I couldn't find the answer in document."
"""),
    ("human",
     """Context:
{context}

Question:
{question}
""")
])

print("Welcome to Rag system")
print("Enter '0' to end the chat")
print("--------------------------------")

# Chat loop
while True:
    question = input("You: ")

    if question == "0":
        print("Thank you for using the AI Assistant")
        print("--------------------------------")
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    final_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}\n")