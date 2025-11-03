import requests
from langchain_core.documents import Document
from dotenv import load_dotenv
import os 
from src.utils.api_utils import (
    extract_rich_text, 
    get_mapped_unit
)

load_dotenv()

STRAPI_URL = os.getenv("STRAPI_URL")

def _make_request(content_type: str) -> list:
    """Fonction utilitaire interne pour faire la requête HTTP à Strapi."""
    endpoint = f"{STRAPI_URL}/{content_type}?populate=*&pagination[limit]=-1"
    print(f"Tentative de récupération de l'endpoint: {endpoint}")
    
    try:
        response = requests.get(endpoint)
        response.raise_for_status()  # Lève une exception pour 4xx/5xx
        return response.json().get("data",[])
    except requests.exceptions.RequestException as e:
        print(f"Erreur d'accès à Strapi pour {content_type}: {e}")
        return []



# --- Méthode 1 : Fetch Services ---

def fetch_services() -> list[Document]:
    """Récupère toutes les solutions/services et les convertit en Documents LangChain."""
    
    strapi_data = _make_request("services") 
    documents = []

    for item in strapi_data:
        # --- 1. Extraction des champs directement à partir de 'item' ---
        service_id = item.get('id')
        
        # Champs simples
        title = item.get('titre', 'Service non spécifié')
        pitch = item.get('description', '')
        
        # Champ Rich Text
        rich_content_blocks = item.get('description_detailler', [])
        detailed_content = extract_rich_text(rich_content_blocks)
        
        # Champs Composants Répétables
        benefits = []
        for benefit in item.get('benefices_avanages', []):
            b_title = benefit.get('titre', '')
            b_desc = benefit.get('description', '')
            if b_title and b_desc:
                benefits.append(f"BENEFICE: {b_title}. Description: {b_desc}")
        benefits_text = "\n".join(benefits)

        # Champs Indicateurs de Performance
        indicators = []
        for indicator in item.get('indicateurs_performance', []):
            i_title = indicator.get('titre', '')
            i_value = indicator.get('valeur', '')
            i_prefixe = indicator.get('prefixe', '.')
            i_unit_key = indicator.get('unite', 'NOMBRE') # Utiliser 'NOMBRE' par défaut
            
            i_unit = get_mapped_unit(i_unit_key) 
            if i_prefixe is None :
                i_prefixe = ''
            if i_title and i_value is not None:
                
                unit_display = f" {i_unit}" if i_unit else ""
                indicators.append(f"INDICATEUR: {i_prefixe} {i_value} {i_unit}  {i_title}")

        indicators_text = "\n".join(indicators)
        
        # --- 2. Création du page_content (inchangé) ---
        if service_id and (pitch or detailed_content):
            page_content = (
                f"**FICHE TECHNIQUE SERVICE/SOLUTION**\n"
                f"Titre du Service: {title}\n"
                f"Synthèse (Pitch): {pitch}\n"
                f"--------------------------------------\n"
                f"DETAILS COMPLETS:\n{detailed_content}\n"
                f"--------------------------------------\n"
                f"LISTE DES AVANTAGES:\n{benefits_text}\n"
                f"--------------------------------------\n"
                f"MESURES DE PERFORMANCE:\n{indicators_text}"
            )
            
            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        'source': f"Service ID: {service_id}", 
                        'type': 'Service/Solution',
                        'name': title
                    }
                )
            )
    print(f"Chargement réussi : {len(documents)} services/solutions.")
    return documents

# --- Méthode 2 : Fetch Articles ---

def fetch_articles() -> list[Document]:
    """Récupère tous les articles et les convertit en Documents LangChain."""
    
    strapi_data = _make_request("articles") # Assurez-vous que 'articles' est le nom de l'API
    documents = []

    for item in strapi_data:
        attributes = item.get('attributes', {})
        article_id = item.get('id')
        
        # 🚨 Champs spécifiques aux Articles (à ajuster si besoin)
        title = attributes.get('Titre', 'Titre non spécifié')
        content = attributes.get('Contenu') 
        
        if content and article_id:
            # Création du contenu de la page : on peut combiner Titre et Contenu pour une meilleure recherche
            page_content = f"Titre de l'Article: {title}\nContenu: {content}"
            
            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        'source': f"Article ID: {article_id}", 
                        'type': 'Article',
                        'title': title
                    }
                )
            )
    print(f"Chargement réussi : {len(documents)} articles.")
    return documents


# --- Fonction d'Agrégation ---

def fetch_all_content() -> list[Document]:
    """Appelle toutes les fonctions de récupération et agrège les résultats."""
    all_docs = []
    all_docs.extend(fetch_articles())
    all_docs.extend(fetch_services())
    return all_docs

print("Documents")
print(fetch_services())