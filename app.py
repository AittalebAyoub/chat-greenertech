# Fichier : main.py (API FastAPI)

import os
import json
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from src.agent.rag_agent import generate_answer_direct, update_vector_store 
from src.schema.schemas import *
from fastapi import FastAPI, Request, HTTPException, Header

# --- Configuration et Initialisation ---

# Charge les variables d'environnement
load_dotenv() 
# Les variables sont lues globalement
load_dotenv()
SECRET_HEADER_KEY = "X-RAG-Secret-Token" 
WEBHOOK_SECRET = os.getenv("STRAPI_WEBHOOK_SECRET") 


app = FastAPI(
    title="GreenTech RAG Agent API",
    description="API de génération augmentée par récupération (RAG) avec mémoire conversationnelle.",
    version="1.0.0",
)

# Configuration CORS pour le développement
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Autorise toutes les origines pour le développement
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Endpoints FastAPI ---

@app.get("/")
def read_root():
    return {"message": "Bienvenue à l'API GreenTech RAG Agent. Utilisez l'endpoint /ask."}

@app.post("/ask/{id_thread}", response_model=APIResponse)
async def ask_agent(request_data: QueryRequest , id_thread):
    """
    Endpoint principal pour interroger l'agent RAG avec mémoire.
    """
    try:
        user_query = request_data.query
        
        print(f"--> Requête API reçue : {user_query}")
        
        # Appel à la fonction RAG structurée qui gère la mémoire
        # generate_answer_direct retourne un dictionnaire {'reponse': '...', 'followup_question': '...'}
        answer_dict = generate_answer_direct(user_query , id_thread)
        
        # Récupération de l'historique pour l'information de l'API
        # current_history = memory.load_memory_variables({})["chat_history"]
        
        # Validation et retour de la réponse structurée
        response_data = RAGResponseData(**answer_dict)

        return APIResponse(
            query=user_query,
            response_data=response_data,
            full_history_length=len(user_query)
        )

    except Exception as e:
        print(f"Erreur interne lors du traitement de la requête : {e}")
        # Renvoyer une erreur 500 générique
        raise HTTPException(status_code=500, detail=f"Erreur serveur interne: {str(e)}")


@app.post("/strapi-webhook-receiver")
async def handle_strapi_webhook(
    request: Request, 
    # Récupère l'en-tête standard Strapi pour identifier l'événement
    x_strapi_event: str | None = Header(None), 
    # Récupère l'en-tête de sécurité personnalisé défini dans Strapi
    secret_token: str | None = Header(None, alias=SECRET_HEADER_KEY) 
):
    """
    Endpoint cible qui vérifie le token de sécurité avant de déclencher l'indexation RAG.
    """
    
    # --- 1. Vérification de Sécurité (Token) ---
    if not secret_token or secret_token != WEBHOOK_SECRET:
         # HTTP 403 Forbidden indique une tentative d'accès non autorisée
         raise HTTPException(status_code=403, detail="Token de sécurité manquant ou invalide.")

    # --- 2. Vérification de l'Événement ---
    # Si Strapi n'envoie même pas d'événement (ce qui ne devrait pas arriver)
    if not x_strapi_event:
        raise HTTPException(status_code=400, detail="Header 'X-Strapi-Event' manquant.")
        
    # --- 3. Filtrage du type d'événement (Publication) ---
    if "entry.publish" in x_strapi_event:
        try:
            # Lit le corps du message (payload) envoyé par Strapi
            payload = await request.json()
            model_name = payload.get("model") 

            # Filtrer pour les modèles pertinents (services, partenaires, blogs)
            if model_name in ["services", "partenaires", "blogs"]:
                print(f"Webhook reçu : Publication du modèle '{model_name}'. Démarrage de l'indexation...")
                
                # --- 4. Déclenchement de l'Indexation ---
                # Appel de la fonction asynchrone pour éviter de bloquer l'API si l'indexation est longue
                # Note: update_vector_store doit idéalement être exécuté dans un thread séparé
                # Mais pour la simplicité, nous l'appelons directement.
                update_vector_store() 
                
                return {"status": "success", "message": f"Indexation RAG déclenchée pour le modèle : {model_name}."}
            
            else:
                # Répondre 200/OK mais ignorer si ce n'est pas un modèle RAG
                return {"status": "ignored", "message": f"Événement ignoré pour le modèle : {model_name}."}

        except Exception as e:
            print(f"Erreur de traitement du webhook (payload ou indexation): {e}")
            raise HTTPException(status_code=500, detail=f"Erreur interne lors du traitement du webhook: {str(e)}")

    else:
        # Ignorer les événements non pertinents (create, update, delete, etc., si publish est géré séparément)
        return {"status": "ignored", "message": f"Événement Strapi non pertinent : {x_strapi_event}."}

@app.post('/update_index')
def update_kb():
    """Endpoint pour déclencher manuellement la mise à jour de l'index FAISS."""
    try:
        update_vector_store()
        return {
            "status": "success", 
            "message": "L'indexation de la base de connaissances Strapi a été démarrée."
        }
    except Exception as e:
        return {"error": f"Erreur lors de la mise à jour de l'index: {str(e)}"}