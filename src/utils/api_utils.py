import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
import wave
import json
import base64
import io
from google import genai
from google.genai import types
import base64

load_dotenv() 
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY_AUDIO"))

UNIT_MAP = {
    "POURCENTAGE": "%",
    "DIRHAM": "MAD",
    "HECTARE": "Ha",
    "POIDS_KG": "kg",
    "TEMPS_JOURS": "jours",
    "NOMBRE": "" 
}

def get_mapped_unit(unit_key: str) -> str:
    """Retourne le symbole d'unité mappé ou la clé originale si non trouvée."""
    return UNIT_MAP.get(unit_key.upper(), unit_key)

def extract_rich_text(rich_text_array: list) -> str:
    """
    Extrait le texte de la structure Rich Text/Blocks de Strapi OU
    Extrait le texte des composants dynamiques de Strapi.
    """
    texts = []
    if not isinstance(rich_text_array, list):
        return ""
        
    for block in rich_text_array:
        # --- CAS 1 : C'est un bloc Lexical simple (comme dans 'description_detailler' des services) ---
        if block.get('type') == 'paragraph' and 'children' in block:
            for child in block['children']:
                if child.get('type') == 'text' and 'text' in child:
                    texts.append(child['text'])
        
        # --- CAS 2 : C'est un Composant Dynamique (comme dans 'content' du blog) ---
        component_type = block.get('__component')
        
        if component_type == "bloc.paragraphe-riche":
            # Le texte est sous la clé 'texte', qui est elle-même un tableau Lexical
            if 'texte' in block and isinstance(block['texte'], list):
                texts.append(extract_rich_text(block['texte'])) # Récursivité pour traiter le Rich Text
        
        elif component_type == "bloc.citation":
            # La citation est directement sous 'texte_citation'
            quote = block.get('texte_citation', '')
            source = block.get('source', '')
            if quote:
                texts.append(f"CITATION (Source: {source}): \"{quote}\"")

        # Gérer la légende des images pour un peu de contexte
        elif component_type == "bloc.image-pleine-page":
            legend = block.get('legende', '')
            if legend:
                texts.append(f"LÉGENDE D'IMAGE: {legend}")
                
        # Ajoutez d'autres types de composants ici si nécessaire (ex: liste, titre)

    # Nous utilisons un espace double pour séparer les blocs, ce qui est meilleur pour le Text Splitter
    return '\n\n'.join(texts)

def get_embeddings():
    """Retourne l'instance du modèle d'embeddings HuggingFace."""
    MODEL_EMBEDDING_NAME = os.getenv("MODEL_EMBEDDING_NAME")
    return HuggingFaceEmbeddings(model_name=MODEL_EMBEDDING_NAME)


def wave_file(filename, pcm, channels=1, rate=24000, sample_width=2):
   with wave.open(filename, "wb") as wf:
      wf.setnchannels(channels)
      wf.setsampwidth(sample_width)
      wf.setframerate(rate)
      wf.writeframes(pcm)

def get_audio(agent_reponse):
    try:
        response = client.models.generate_content(
           model="gemini-2.5-flash-preview-tts",
           contents=agent_reponse,
           config=types.GenerateContentConfig(
              response_modalities=["AUDIO"],
              speech_config=types.SpeechConfig(
                  voice_config=types.VoiceConfig(
                     prebuilt_voice_config=types.PrebuiltVoiceConfig(
                         voice_name='Puck', 
                     )
                  )
              ),
           )
        )
        
        audio_data_bytes = response.candidates[0].content.parts[0].inline_data.data
        mime_type = response.candidates[0].content.parts[0].inline_data.mime_type 
        file_name = 'audios/out_audio.wav'
        
        # Créer le fichier WAV complet
        wave_file(
            filename=file_name, 
            pcm=audio_data_bytes, 
            channels=1, 
            rate=24000, 
            sample_width=2 
        )
        
        # ✅ CORRECTION : Lire le fichier WAV complet (pas juste les données PCM)
        with open(file_name, 'rb') as wav_file:
            wav_complete_bytes = wav_file.read()
        
        # Encodage du fichier WAV complet en Base64
        audio_base64 = base64.b64encode(wav_complete_bytes).decode('utf-8')

        # Retour avec le bon mime_type
        return audio_base64, "audio/wav"

    except Exception as e:
        print(f'utils erreur ; {e}')
        return None, "audio/wav"