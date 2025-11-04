from pydantic import BaseModel, Field

class RAGAnswer(BaseModel):
    """Schéma de sortie structuré pour l'agent RAG."""
    
    # 🚨 Champ de réponse principale (nom francophone conservé si pertinent pour l'API)
    reponse: str = Field(
        description="La réponse factuelle et complète à la question de l'utilisateur, basée sur le contexte fourni."
    )
    
    # 🚨 NOUVEAU NOM DU CHAMP
    followup_question: str = Field(
        description="Une question de suivi pertinente que l'agent propose à l'utilisateur pour l'inciter à continuer la conversation ou à explorer des détails connexes (Ex: 'Voulez-vous en savoir plus sur les tarifs ?'). Retournez une chaîne vide ('') si la réponse est finale et ne nécessite pas de suivi."
    )