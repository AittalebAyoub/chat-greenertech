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
from src.schema.schemas import RAGAnswer
from src.controllers.strapi_fetcher import fetch_all_content
from langchain_text_splitters import RecursiveCharacterTextSplitter
import shutil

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


def generate_answer_direct(user_query: str) -> str:
    """
    Répond à la requête de l'utilisateur en utilisant la méthode RAG directe :
    1. Récupère le contexte depuis FAISS.
    2. Crée une liste de messages (System + User/Context).
    3. Appelle directement ChatOpenAI (ou votre configuration OpenRouter).
    """
    print(f"🔄 Début du RAG direct pour la requête : {user_query}")
    embeddings = get_embeddings()
    vector_store = None
    try:
        # 🚨 Chargement LOCAL de l'index à chaque appel 🚨
        vector_store = FAISS.load_local(
            folder_path=FAISS_PATH, 
            embeddings=embeddings, 
            allow_dangerous_deserialization=True
        )
        print(f"DEBUG RAG: Index FAISS chargé depuis le disque.")
        
    except Exception as e:
        print(f"Erreur: Impossible de charger l'index FAISS. Détail: {e}")
        # Si le chargement échoue (index supprimé), l'agent DOIT s'arrêter ou répondre poliment.
        # Vous ne pouvez pas continuer sans vector_store.
        
        # Retourner une réponse d'erreur structurée dans ce cas
        return {
            "reponse": "Je n'ai pas pu accéder à ma base de connaissances. Veuillez réessayer plus tard.",
            "followup_question": ""
        }
    # Recherche des documents les plus pertinents (ici, les 3 meilleurs chunks)
    retrieved_docs = vector_store.similarity_search(user_query, k=8)
    
    # Formater le contexte pour le LLM
    context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
    print("Voici le context : ")
    print(context)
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