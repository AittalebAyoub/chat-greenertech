import requests
from langchain_core.documents import Document
from dotenv import load_dotenv
import os 
from src.utils.api_utils import (
    extract_rich_text, 
    get_mapped_unit
)
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

STRAPI_URL = os.getenv("STRAPI_URL")

def _make_request(content_type: str) -> list:
    """Fonction utilitaire interne pour faire la requête HTTP à Strapi."""
    endpoint = f"{STRAPI_URL}/{content_type}?populate=*"
    print(f"Tentative de récupération de l'endpoint: {endpoint}")
    
    try:
        response = requests.get(endpoint)
        response.raise_for_status()  # Lève une exception pour 4xx/5xx
        return response.json().get("data",[])
    except requests.exceptions.RequestException as e:
        print(f"Erreur d'accès à Strapi pour {content_type}: {e}")
        return []

def fetch_greenertech_pdf() -> list[Document]:
    """
    Charge un fichier PDF (data/greenertech.pdf) et le convertit en Documents LangChain.
    Chaque page devient un Document séparé avec des métadonnées cohérentes.
    """
    
    pdf_path = "./data/grennertech.pdf"
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Le fichier PDF est introuvable : {pdf_path}")
    
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  
   
    documents = []
    
    for page in pages:
        # Création d'un texte enrichi pour ajouter du contexte
        page_content = (
            "**Présentation d'entreprise GreenerTech**\n"
            f"Fichier : greenertech.pdf\n"
            f"Page : {page.metadata.get('page', 'N/A')}\n"
            "--------------------------------------\n"
            f"{page.page_content}"
        )
        
        documents.append(
            Document(
                page_content=page_content,
                metadata={
                    "source": "greenertech.pdf",
                    "type": "PDF",
                    "page": page.metadata.get("page", None)
                }
            )
        )
    
    print(f"Chargement réussi : {len(documents)} pages PDF indexées.")
    return documents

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
                f"**Les SERVICE et SOLUTION propos par GrennerTech **\n"
                f"Titre du Service et solution : {title}\n"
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

def fetch_blogs() -> list[Document]:
    """Récupère tous les articles de blog et les convertit en Documents LangChain."""
    
    
    strapi_data = _make_request("blogs") 
    documents = []

    for item in strapi_data:
        # Les champs sont directement sous 'item'
        blog_id = item.get('id')
        
        title = item.get('titre', 'Titre de blog non spécifié')
        author = item.get('auteur', 'Auteur inconnu')
        pub_date = item.get('date_publication', 'Non daté')
        read_time = item.get('temps_lecture', 0)
        
        # Le contenu est dans le tableau de composants 'content'
        content_components = item.get('content', [])
        
        # Utiliser la fonction utilitaire mise à jour pour extraire le texte
        blog_content = extract_rich_text(content_components)
        
        if blog_id and blog_content:
            # Création du contenu de la page : inclure le titre et l'auteur pour le contexte
            page_content = (
                f"**BLOG ARTICLE de GrennerTech **\n"
                f"Titre: {title}\n"
                f"Auteur: {author}\n"
                f"Date: {pub_date} (Lecture: {read_time} min)\n"
                f"--------------------------------------\n"
                f"CONTENU COMPLET:\n{blog_content}"
            )
            
            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        'source': f"Blog ID: {blog_id}", 
                        'type': 'Blog',
                        'title': title
                    }
                )
            )
    print(f"Chargement réussi : {len(documents)} articles de blog.")
    return documents

# --- Méthode 2 : Fetch Partners ---

def fetch_partners() -> list[Document]:
    """Récupère tous les partenaires et les convertit en Documents LangChain."""
    
    
    strapi_data = _make_request("partenaires") 
    documents = []

    for item in strapi_data:
        # Les champs sont directement sous 'item'
        partner_id = item.get('id')
        name = item.get('nom', 'Partenaire non spécifié')
        website = item.get('site_web', 'Non spécifié')
        
        description = item.get('description', '') 
        
        if partner_id and name:
            # Création du contenu de la page : Très factuel.
            page_content = (
                f"Les Partenaires de GrennerTech"
                f"**FICHE PARTENAIRE STRATEGIQUE**\n"
                f"Nom de l'Organisation: {name}\n"
                f"Site Web: {website}\n"
                f"Rôle/Description: {description}"
            )
            
            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        'source': f"Partenaire ID: {partner_id}", 
                        'type': 'Partenaire',
                        'name': name
                    }
                )
            )
    print(f"Chargement réussi : {len(documents)} partenaires.")
    return documents

# --- Fonction d'Agrégation ---
def fetch_all_content() -> list[Document]:
    """Appelle toutes les fonctions de récupération et agrège les résultats."""
    all_docs = []
    
    # Récupération des contenus principaux
    all_docs.extend(fetch_greenertech_pdf())
    all_docs.extend(fetch_services())
    all_docs.extend(fetch_blogs()) 
    all_docs.extend(fetch_partners())
    
    return all_docs
