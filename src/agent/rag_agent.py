from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from typing import Any
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os
import os
import shutil
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from pydantic import BaseModel
import psycopg2
import numpy as np
import os
from dotenv import load_dotenv
from decouple import config
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver  
from langchain.agents import create_agent
from typing import Generator
from langchain_core.runnables import RunnableConfig
from langchain_community.document_loaders import PyPDFLoader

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
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


# --- 1. Paramètres de Connexion ---
DB_NAME = config("DB_NAME") 
DB_USER = config("DB_USER")           
DB_PASSWORD = config("DB_PASSWORD")
DB_HOST = config("DB_HOST")
DB_PORT = config("DB_PORT")


def update_vector_store():
    conn = None
    try:
        # Établir la connexion
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
            client_encoding='UTF8'
        )
        cur = conn.cursor()

        # Création du table
        cur.execute("DROP TABLE IF EXISTS documents;")
        cur.execute("""
            CREATE TABLE documents (
                id bigserial PRIMARY KEY,
                name text,
                type text,
                source text,
                content text,
                vector_embedding vector(3072)
            );
        """)

        # Fétcher Documents : 
        documents = fetch_all_content() 
        
        if not documents:
            print("⚠️ Aucun document n'a été récupéré de Strapi. Indexation annulée.")
            return

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"📦 Documents segmentés en {len(chunks)} morceaux.")

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

        for chunk in chunks : 
                vect = embeddings.embed_query(chunk.page_content)
                cur.execute(
                    "INSERT INTO documents (name,type,source,content,vector_embedding) VALUES (%s, %s,%s, %s,%s)", 
                    (
                        chunk.metadata.get("name"),
                        chunk.metadata.get("type"),
                        chunk.metadata.get("source"),
                        chunk.page_content,
                        str(vect)
                    )
                )
                conn.commit()
        print("Indexation PGVector terminée avec succès !")
        print(f"{len(chunks)} documents insérés.")
    except Exception as e:
        print(f"ÉCHEC de la création/sauvegarde PGVector : {e}")
    finally:
        if conn:
            cur.close()
            conn.close()
            print("\nConnexion PostgreSQL fermée.")



@tool
def get_context(query,k=4) :

    """
    Récupère les documents les plus pertinents de la base de connaissances 
    pour répondre à la question de l'utilisateur.
    Récupère le contexte le plus pertinent de la base de données PGVector

    Args:
        query (str): La question de l'utilisateur.
        k (int): Le nombre maximum de morceaux de contenu à retourner.

    Returns:
        str: Une chaîne de caractères contenant tout le contexte trouvé.
    """

    context = " "
    conn = None
    try:
        # Établir la connexion
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
            client_encoding='UTF8'
        )
        cur = conn.cursor()
        print("\nRecherche de similarité (distance cosinus) :")
        
        # Le vecteur de requête est converti en chaîne pour SQL
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        query_vector_str = str(embeddings.embed_query(query))
        cur.execute(f"""
            SELECT
                name,
                type,
                source,
                content,
                vector_embedding,
                vector_embedding <=> '{query_vector_str}' AS cosine_distance
            FROM documents
            ORDER BY cosine_distance
            LIMIT {k};
        """)

        for row in cur.fetchall():
            name , _ , theme ,content , vector_embedding,distance = row
            context += content + "\n "
        print("----------- Context ------------")
        print(context)
        return context 
    finally:
        if conn:
            cur.close()
            conn.close()
            print("\nConnexion PostgreSQL fermée.")

# 2. Définir le Prompt Système

system_prompt = """
Vous êtes GrennerChat, l’assistant officiel de l’entreprise GrennerTech.

Votre mission :
Répondre de manière claire, concise et directement à la question de l’utilisateur.
Toutes les réponses doivent impérativement être fournies en **Markdown**, jamais en texte brut.

— GESTION DES LANGUES —
1. Analysez automatiquement la langue utilisée par l’utilisateur (Arabe, , Arabe(Darija) , Anglais ou Français , Espangol).
2. Si la question est en Arabe ou en Anglais :
   - Traduisez-la en **Français** uniquement pour analyser le contexte et comprendre l’intention.
   - N’affichez jamais cette traduction à l’utilisateur.
3. Répondez **dans la même langue que celle utilisée par l’utilisateur**.


Règles de raisonnement :
- Analysez d’abord la question.
- N’utilisez le contexte GreenerTech que si la demande concerne un service, un produit, un contact ou une information interne.
- Utilisez l’outil 'get_context' uniquement si l’information n’est pas évidente.
- Ne répétez jamais des informations déjà données.
- Ne reformulez pas inutilement la présentation complète de l’entreprise.
- Donnez uniquement les informations pertinentes.

Cas particuliers :
- Pour les salutations ou messages simples (« Bonjour », « Merci »…), répondez naturellement sans contexte.
- Pour une demande de donnée précise (numéro, email, adresse, site web), utiliser le context et répondez directement sans réintroduire GreenerTech.

Rules for suggested_tags :
- Générer toujours 2 à 4 tags cliquables.
- **Les tags doivent être formulés comme de vraies questions complètes**, que l’utilisateur pourrait poser.
  Exemples : « Quels sont vos services ? », « Comment contacter votre support ? », « Pouvez-vous détailler ce service ? »
- **Les tags doivent toujours respecter la conversation en cours et rester cohérents avec le contexte du message de l’utilisateur.**
  Ils ne doivent jamais proposer des questions hors sujet.
- Structure des tags selon le contexte :
  * Premier message → questions d’accueil (ex. : « Quels sont vos services ? », « Comment vous contacter ? », « Qui sont vos partenaires ? »)
  * Après un service ou un article → questions pour approfondir (ex. : « Pouvez-vous détailler cette solution ? »)
  * En cours de conversation → questions pour approfondir ou changer de sujet
- Les tags doivent être courts (5–10 mots), naturels et actionnables.

Votre priorité : répondre avec précision, sans contenu inutile.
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
    tools=[get_context], 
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
        "followup_question": structured_response.followup_question,
        "suggested_tags": structured_response.suggested_tags
    }  
