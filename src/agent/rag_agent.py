from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from typing import Any
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
import os
import shutil
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from pydantic import BaseModel

# --- IMPORTS LANGCHAIN / LANGGRAPH ---
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver  
from langchain.agents import create_agent

# --- IMPORTS PROJETS LOCAUX ---
# Assurez-vous que ces fichiers existent et contiennent les définitions
from src.schema.schemas import RAGAnswer, RAGState # RAGAnswer et RAGState doivent être définies ici
from src.utils.api_utils import get_embeddings
from src.controllers.strapi_fetcher import fetch_all_content

from src.schema.schemas import RAGAnswer

# --- CONFIGURATION GLOBALE ---
load_dotenv()
FAISS_PATH = os.getenv("FAISS_INDEX_PATH")
CHECKPOINTER = InMemorySaver()
parser = JsonOutputParser(pydantic_object=RAGAnswer)

## ⚙️ Indexation et Mise à Jour FAISS

def update_vector_store():
    """
    1. Supprime l'ancien index.
    2. Récupère les documents, les segmente.
    3. Crée et sauvegarde le NOUVEL index FAISS.
    """
    
    # ÉTAPE 1 : SUPPRESSION DE L'ANCIEN INDEX 
    if os.path.exists(FAISS_PATH):
        try:
            shutil.rmtree(FAISS_PATH) 
            print(f"🗑️ Ancien index FAISS supprimé à l'emplacement : {FAISS_PATH}")
        except Exception as e:
            print(f"❌ Erreur lors de la suppression de l'ancien index : {e}")
            pass 
            
    print("🚀 Début de l'indexation de la base de connaissances Strapi vers FAISS...")
    
    documents = fetch_all_content() 
    
    if not documents:
        print("⚠️ Aucun document n'a été récupéré de Strapi. Indexation annulée.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"📦 Documents segmentés en {len(chunks)} morceaux.")

    embeddings = get_embeddings()
    
    # ÉTAPE 2 : CRÉATION DU NOUVEL INDEX FAISS
    print(f"💾 Création de l'index FAISS et stockage dans : {FAISS_PATH}...")
    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(FAISS_PATH)
        print("🎉 Indexation FAISS terminée avec succès !")
    except Exception as e:
        print(f"❌ ÉCHEC de la création/sauvegarde FAISS : {e}")


load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
FAISS_PATH = os.getenv("FAISS_INDEX_PATH")

# Variable globale pour stocker l'instance du retriever chargé
retriever = None


def get_retriever():
    """Charge l'index FAISS du disque et retourne l'objet retriever."""
    global retriever
    if retriever is not None:
        return retriever
        
    try:
        embeddings = get_embeddings()
        vector_store = FAISS.load_local(
            folder_path=FAISS_PATH, 
            embeddings=embeddings, 
            allow_dangerous_deserialization=True
        )
        retriever = vector_store.as_retriever(search_kwargs={"k": 6})
        return retriever
    except Exception as e:
        print(f"Erreur de chargement FAISS/Retriever : {e}. Le retriever est désactivé.")
        return None

# Vous pouvez commenter cette ligne si vous préférez un chargement paresseux dans la fonction d'outil.

retriever = get_retriever() 
# 2. Définir le Prompt Système


@tool
def retriever_tool(query: str) -> str:
    """
    Récupère les documents les plus pertinents de la base de connaissances 
    pour répondre à la question de l'utilisateur.
    """
    current_retriever = get_retriever() # Récupère l'instance globale
    
    if not current_retriever:
        return "Erreur: Le retriever n'est pas initialisé. Aucune base de connaissances disponible."
        
    docs = current_retriever.invoke(query)
    context = "\n---\n".join([doc.page_content for doc in docs])
    
    return "Contexte de l'entreprise:\n" + context


system_prompt = """Vous êtes GrennerChat, l'agent expert de l'entreprise GrennerTech.
Votre rôle est de répondre aux questions des utilisateurs.

Raisonnez toujours avant d'agir. Si vous avez besoin d'informations spécifiques sur 
GrennerTech (services, partenaires, blogs, etc.), utilisez l'outil 'retriever_tool' 
pour récupérer le contexte nécessaire AVANT de répondre.

Si la question est une salutation (ex: Bonjour) ou une question de suivi, 
vous pouvez répondre directement sans utiliser l'outil.
"""

@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Conserve uniquement les derniers messages pour respecter la fenêtre de contexte."""
    messages = state["messages"]

    if len(messages) <= 3:
        return None 
    
    first_msg = messages[0] 
    recent_messages = messages[-3:] if len(messages) % 2 == 0 else messages[-4:]
    new_messages = [first_msg] + recent_messages

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages
        ]
    }

# --- Initialisation de l'Agent (Globale pour la Mémoire) ---
AGENT_INSTANCE = create_agent(
    model = init_chat_model(f"google_genai:{os.getenv('GOOGLE_MODEL_NAME')}"),
    tools=[retriever_tool], 
    middleware=[trim_messages],
    checkpointer=InMemorySaver(), 
    system_prompt = system_prompt,
    response_format = RAGAnswer
)

def generer_reponse(user_input: str, thread_id: str) -> dict:
 
    # 1. Préparation de la configuration (pointage vers la mémoire du thread)
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id # Utilise l'ID pour charger/sauvegarder l'état
        }
    }
    
    input_data = {"messages": user_input} 
  

    # 3. Appel à l'agent persistant
    resultat = AGENT_INSTANCE.invoke(input_data, config)
    
    # 4. Extraction des données structurées
    structured_response = resultat["structured_response"]
    

    return {
        "reponse": structured_response.reponse,
        "followup_question": structured_response.followup_question
    }
