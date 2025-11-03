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
    """Extrait le texte de la structure Rich Text/Blocks de Strapi."""
    texts = []
    if not isinstance(rich_text_array, list):
        return ""
        
    for block in rich_text_array:
        if block.get('type') == 'paragraph' and 'children' in block:
            for child in block['children']:
                if child.get('type') == 'text' and 'text' in child:
                    texts.append(child['text'])
    return '\n'.join(texts)