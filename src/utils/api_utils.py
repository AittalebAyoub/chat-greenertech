import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv() 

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