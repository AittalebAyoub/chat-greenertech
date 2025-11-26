# Fichier : main.py (API FastAPI)
import os
import json
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from src.agent.rag_agent import generer_reponse , update_vector_store 
from src.schema.schemas import *
from fastapi import FastAPI, Request, HTTPException, Header , UploadFile, File, Form

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import tempfile

from typing import Optional
from src.utils.api_utils import wave_file , get_audio
from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any
import asyncio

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

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-small"

# Les variables globales (pipe) pour être accessibles dans l'endpoint
pipe = None

try:
    print("--- Chargement du modèle Whisper (STT) ---")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
    print("Modèle Whisper chargé avec succès.")
except Exception as e:
    print(f"Erreur FATALE lors du chargement de Whisper : {e}")
    # Si le chargement échoue, l'API ne pourra pas traiter l'audio, mais elle continuera pour le texte si possible.

# --- Endpoints FastAPI ---

@app.get("/")
def read_root():
    return {"message": "Bienvenue à l'API GreenTech RAG Agent. Utilisez l'endpoint /ask."}


@app.post("/ask/{id_thread}", response_model=APIResponse)
async def ask_agent(
    id_thread: str,
    query: Optional[str] = Form(None),           
    audio_file: Optional[UploadFile] = File(None) 
):
    """
    Endpoint principal pour interroger l'agent RAG avec mémoire, supportant les entrées texte et audio.
    """
    
    user_query = None
    
    # 2.1. --- Traitement de l'Audio (Prioritaire) ---
    if audio_file and audio_file.filename and pipe is not None:
        
        # Vérification des capacités
        if pipe is None:
             raise HTTPException(status_code=503, detail="Le service de reconnaissance vocale n'est pas disponible.")
        
        # Sauvegarde temporaire
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(await audio_file.read())
            tmp_file_path = tmp_file.name
            
        try:
            # Transcription STT (Votre pipeline Whisper)
            print(f"--> Transcription de l'audio pour le thread {id_thread}...")
            transcription_result = pipe(tmp_file_path)
            user_query = transcription_result["text"]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Erreur de transcription audio: {str(e)}")
        finally:
            os.remove(tmp_file_path) # Nettoyage

    # 2.2. --- Traitement du Texte Saisi ---
    elif query:
        user_query = query
    
    # 2.3. --- Validation de l'Entrée ---
    else:
        raise HTTPException(status_code=400, detail="Veuillez fournir un texte via 'query' ou un fichier audio via 'audio_file'.")
        
    # --- 3. Logique RAG/Agent  ---
    try:
        print(f"--> Requête finale à l'agent : {user_query}")
        
        # Appel à votre fonction RAG structurée (generer_reponse)
        answer_dict = generer_reponse(user_query, id_thread)
        # Validation et retour de la réponse structurée
        response_data = RAGResponseData(**answer_dict)
        return APIResponse(
            query=user_query,
            response_data=response_data
        )

    except Exception as e:
        print(f"Erreur interne lors du traitement de la requête RAG : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur serveur interne dans l'agent RAG: {str(e)}")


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
    """Endpoint pour déclencher manuellement la mise à jour de la base de connaissances."""
    try:
        update_vector_store()
        return {
            "status": "success", 
            "message": "L'indexation de la base de connaissances Strapi a été démarrée."
        }
    except Exception as e:
        return {"error": f"Erreur lors de la mise à jour de l'index: {str(e)}"}


@app.post("/generate_audio/{id_thread}", response_model=Dict[str, Any])
async def generate_audio(id_thread: str, full_text: str = Body(..., embed=True)):
    """
    Endpoint déclenché par le client pour générer l'audio (TTS) après la réception du texte complet.
    
    Args:
        id_thread: L'ID du thread (pour référence).
        full_text: Le texte complet accumulé par le client pendant la phase de streaming.
        
    Returns:
        Un dictionnaire contenant l'audio encodé en Base64 et son type MIME.
    """
    
    print(f"--> Début de la génération audio pour le thread {id_thread}")
    print(f"Texte à synthétiser : {full_text[:100]}...")

    try:

        audio_base64, audio_mime_type = await asyncio.to_thread(get_audio, full_text)
        
        print(f"--> Génération audio terminée. Taille: {len(audio_base64)} octets Base64.")
        
        # --- 2. Retour de l'Audio au Client ---
        return {
            "audio_base64": audio_base64,
            "audio_mime_type": audio_mime_type
        }

    except Exception as e:
        print(f"Erreur interne lors de la génération audio : {e}")
        # En cas d'erreur TTS, on informe le client
        raise HTTPException(status_code=500, detail=f"Erreur serveur interne dans le service TTS: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)