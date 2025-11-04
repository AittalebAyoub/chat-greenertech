# Fichier : rag_agent.py (Version Agentic - Tool Calling)

import os
from dotenv import load_dotenv

# Imports existants pour FAISS et Embeddings

from langchain_community.vectorstores import FAISS 
from langchain_openai import ChatOpenAI 
from langchain_core.prompts import PromptTemplate

# 🚨 NOUVEAUX IMPORTS POUR L'AGENT ET LES TOOLS
from langchain.tools import tool 
from langchain_core.messages import SystemMessage, HumanMessage
from src.utils.api_utils import get_embeddings
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from src.schema.response_schema import RAGAnswer
# --- Configurations ---

load_dotenv() 
FAISS_PATH = os.getenv("FAISS_INDEX_PATH")
parser = JsonOutputParser(pydantic_object=RAGAnswer)

# --- 1. Récupération du Contexte (FAISS) ---
    
embeddings = get_embeddings()
try:
        # Charge l'index FAISS
    vector_store = FAISS.load_local(
            folder_path=FAISS_PATH, 
            embeddings=embeddings, 
            allow_dangerous_deserialization=True
    )
except Exception as e:
    print(f"Erreur: Impossible de charger l'index FAISS. Détail: {e}")

def generate_answer_direct(user_query: str) -> str:
    """
    Répond à la requête de l'utilisateur en utilisant la méthode RAG directe :
    1. Récupère le contexte depuis FAISS.
    2. Crée une liste de messages (System + User/Context).
    3. Appelle directement ChatOpenAI (ou votre configuration OpenRouter).
    """
    print(f"🔄 Début du RAG direct pour la requête : {user_query}")

    # Recherche des documents les plus pertinents (ici, les 3 meilleurs chunks)
    retrieved_docs = vector_store.similarity_search(user_query, k=3)
    
    # Formater le contexte pour le LLM
    context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
    
    # --- 2. Initialisation du LLM (OpenAI ou OpenRouter) ---

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_MODEL_NAME"),
        api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
        max_retries=2
    )
    model_structured = model.with_structured_output(RAGAnswer)
    # --- 3. Construction de l'Historique des Messages ---
    
    # 1. Le Message Système (Le rôle de l'IA et les instructions)
    system_instruction = (
        "Vous êtes un agent RAG expert pour GreenTech Solutions. "
        "Votre rôle est de répondre précisément et poliment à la question de l'utilisateur "
        "en utilisant UNIQUEMENT le contexte fourni ci-dessous. "
        "Si le contexte ne contient pas d'information, répondez poliment que vous n'avez pas l'information."
        f"\n\n--- CONTEXTE DE RECHERCHE ---\n{context}"
    )

    messages = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=f"Question de l'utilisateur: {user_query}")
    ]

    # --- 4. Invocation Directe et Retour ---
    
    response = model_structured.invoke(messages)
    return response.model_dump()

# Exécution principale
if __name__ == "__main__":
    # Option 1: Créer/mettre à jour l'index (à faire une fois)
    # update_vector_store()
    
    # Option 2: Utiliser l'index existant pour une requête
    answer = generate_answer_direct("Vous avez des blogs ?")
    print(f"\n📝 Réponse: {answer}")