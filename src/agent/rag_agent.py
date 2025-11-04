import os
from dotenv import load_dotenv

# Imports existants pour FAISS et Embeddings

from langchain_community.vectorstores import FAISS 
from langchain_openai import ChatOpenAI 
from langchain_core.prompts import PromptTemplate

# NOUVEAUX IMPORTS POUR L'AGENT ET LES TOOLS
from langchain.tools import tool 
from langchain_core.messages import SystemMessage, HumanMessage
from src.utils.api_utils import get_embeddings
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from src.schema.schemas import RAGAnswer , RAGState
from src.controllers.strapi_fetcher import fetch_all_content
from langchain_text_splitters import RecursiveCharacterTextSplitter
import shutil


from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel

# --- Configurations ---

load_dotenv() 
FAISS_PATH = os.getenv("FAISS_INDEX_PATH")
parser = JsonOutputParser(pydantic_object=RAGAnswer)

def update_vector_store():
    """
    1. Supprime l'ancien index.
    2. Récupère les documents, les segmente.
    3. Crée et sauvegarde le NOUVEL index FAISS.
    """
    
    # 🚨 ÉTAPE 1 : SUPPRESSION DE L'ANCIEN INDEX 🚨
    if os.path.exists(FAISS_PATH):
        try:
            # os.remove(FAISS_PATH) # Ceci fonctionne si FAISS_PATH est un fichier unique
            # FAISS sauvegarde en tant que dossier, nous utilisons shutil.rmtree pour supprimer le dossier complet
            import shutil
            shutil.rmtree(FAISS_PATH) 
            print(f"🗑️ Ancien index FAISS supprimé à l'emplacement : {FAISS_PATH}")
        except Exception as e:
            print(f"❌ Erreur lors de la suppression de l'ancien index : {e}")
            # Il est conseillé de ne pas s'arrêter ici, car le code va de toute façon le recréer
            pass # Continuer pour recréer l'index
            
    print("🚀 Début de l'indexation de la base de connaissances Strapi vers FAISS...")
    
    documents = fetch_all_content() 
    
    if not documents:
        print("⚠️ Aucun document n'a été récupéré de Strapi. Indexation annulée.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200, 
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"📦 Documents segmentés en {len(chunks)} morceaux.")

    embeddings = get_embeddings()
    # 🚨 ÉTAPE 2 : CRÉATION DU NOUVEL INDEX FAISS
    print(f"💾 Création de l'index FAISS et stockage dans : {FAISS_PATH}...")
    vector_store = FAISS.from_documents(
        chunks, 
        embeddings
    )
    
    # SAUVEGARDE DE L'INDEX SUR LE DISQUE
    # Ceci va recréer le dossier/fichiers FAISS_PATH
    vector_store.save_local(FAISS_PATH)
    print("🎉 Indexation FAISS terminée avec succès !")

# ===== OUTILS (TOOLS) =====
@tool
def retrieve_context(query: str) -> str:
    """Récupère le contexte pertinent de la base FAISS"""
    try:
        embeddings = get_embeddings()
        
        vector_store = FAISS.load_local(
            folder_path=FAISS_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
        
        retrieved_docs = vector_store.similarity_search(query, k=3)
        context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
        return context
        
    except Exception as e:
        return f"Erreur lors de la récupération du contexte: {str(e)}"

# ===== NŒUDS DU GRAPHE =====
def retrieve_node(state: RAGState) -> dict:
    """Nœud 1: Récupère le contexte"""
    last_message = state["messages"][-1].content
    context = retrieve_context.invoke({"query": last_message})
    return {"context": context}

def generate_answer_node(state: RAGState) -> dict:
    """Nœud 2: Génère la réponse structurée"""
    
    # Construire le prompt système
    system_prompt = f"""Vous êtes GrennerChat, l'agent expert de l'entreprise GrennerTech.
Votre rôle unique est d'agir comme un expert en informations, capable de répondre aux requêtes des utilisateurs en vous basant exclusivement sur les documents et données d'entreprise fournis.
--- CONTEXTE DE RECHERCHE ---
{state.get('context', 'Aucun contexte disponible')}"""

    # Initialiser le LLM
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_MODEL_NAME", "gemini-2.0-flash"),
        api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
        max_retries=2
    )
    
    # Structurer la sortie
    llm_structured = llm.with_structured_output(RAGAnswer)
    
    # Préparer les messages
    messages = [
        {"role": "system", "content": system_prompt},
        *state["messages"]
    ]
    
    # Invoquer le modèle
    response = llm_structured.invoke(messages)
    
    # Ajouter la réponse à l'historique
    new_messages = state["messages"] + [
        HumanMessage(content=f"Response: {response.reponse}")
    ]
    
    return {
        "messages": new_messages,
        "context": state.get("context", ""),
        "response_data": response.model_dump()  # Stocker la réponse structurée complète
    }

# ===== CONSTRUCTION DU GRAPHE =====
def build_rag_graph():
    """Construit le graphe LangGraph"""
    
    graph_builder = StateGraph(RAGState)
    
    # Ajouter les nœuds
    graph_builder.add_node("retrieve", retrieve_node)
    graph_builder.add_node("generate", generate_answer_node)
    
    # Définir les transitions
    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "generate")
    graph_builder.add_edge("generate", END)
    
    # Compiler avec checkpointing
    memory = MemorySaver()
    graph = graph_builder.compile(checkpointer=memory)
    
    return graph

# ===== FONCTION PRINCIPALE =====
def generate_answer_direct(user_query: str, thread_id) -> dict:
    """
    Répond à la requête de l'utilisateur en utilisant le RAG avec LangGraph
    
    Args:
        user_query: La question de l'utilisateur
        thread_id: ID de la conversation (pour la mémoire persistante)
    
    Returns:
        Dict contenant la réponse structurée (reponse + followup_question)
    """
    
    # Construire le graphe
    graph = build_rag_graph()
    
    
    try:
        result = graph.invoke(
                {"messages": [HumanMessage(content=user_query)]},
                {"configurable": {"thread_id": thread_id}}  # ← Clé importante !
        )
        
        # Retourner la réponse structurée complète
        return result.get("response_data", {
            "reponse": "Je n'ai pas pu traiter votre requête.",
            "followup_question": ""
        })
        
    except Exception as e:
        return {
            "reponse": "Je n'ai pas pu traiter votre requête. Veuillez réessayer.",
            "followup_question": "",
            "error": str(e)
        }

if __name__ == "__main__":
    
    # 🚨 DÉFINIR UN ID DE THREAD UNIQUE POUR LA SESSION
    TEST_THREAD_ID = "interactive-session-42"
    
    print("=========================================================")
    print("🤖 AGENT RAG INTERACTIF EN LIGNE (LangGraph)")
    print(f"   Thread ID de la session : {TEST_THREAD_ID}")
    print("   Tapez 'quitter' ou 'exit' pour terminer la discussion.")
    print("=========================================================")
    
    # Boucle de conversation infinie
    while True:
        try:
            # 1. Prendre l'entrée de l'utilisateur
            user_input = input("\n❓ VOUS : ")
            
            # 2. Vérifier la commande de sortie
            if user_input.lower() in ["quitter", "exit"]:
                print("\n👋 Merci et au revoir. Session terminée.")
                break
            
            if not user_input.strip():
                continue # Ignorer les entrées vides
            
            # 3. Appel de la fonction de l'agent
            # Utilise le thread_id pour maintenir la mémoire
            response_data = generate_answer_direct(user_input, TEST_THREAD_ID)
            
            # 4. Affichage de la réponse structurée
            reponse = response_data.get('reponse', 'N/A')
            followup = response_data.get('followup_question', 'N/A')
            error = response_data.get('error', None)
            
            print("--- Réponse Agent ---")
            
            if error:
                print(f"❌ ERREUR: Je n'ai pas pu traiter votre requête. ({error})")
            else:
                print(f"🤖 AGENT : {reponse}")
                if followup and followup != "N/A":
                    print(f"💡 Suivi : {followup}")
            
        except KeyboardInterrupt:
            # Gérer CTRL+C pour une sortie propre
            print("\n\n👋 Interruption par l'utilisateur. Session terminée.")
            break
        except Exception as e:
            print(f"\n❌ ERREUR FATALE DANS LA BOUCLE : {e}")
            break