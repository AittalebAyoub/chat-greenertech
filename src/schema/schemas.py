from pydantic import BaseModel, Field
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from typing import Optional

class RAGAnswer(BaseModel):
    """Schéma de sortie structuré pour l'agent RAG."""
    
    
    reponse: str = Field(
        description="La réponse factuelle et complète à la question de l'utilisateur, basée sur le contexte fourni."
    )

    followup_question: str = Field(
        description="Une question de suivi pertinente que l'agent propose à l'utilisateur pour l'inciter à continuer la conversation ou à explorer des détails connexes (Ex: 'Voulez-vous en savoir plus sur les tarifs ?'). Retournez une chaîne vide ('') si la réponse est finale et ne nécessite pas de suivi."
    )


class QueryRequest(BaseModel):
    query: str = Field(description="La question de l'utilisateur à l'agent RAG.")

class RAGResponseData(BaseModel):
    reponse: str
    followup_question: str

# Schéma complet de la réponse API
class APIResponse(BaseModel):
    query: str
    response_data: RAGResponseData
    audio_base64: Optional[str] = None
    audio_mime_type: Optional[str] = None
    status: str = "success"

# ===== STATE DEFINITION =====
class RAGState(TypedDict):
    """État du graphe LangGraph"""
    messages: Annotated[list[BaseMessage], "Messages de conversation"]
    context: str = ""
    retrieved_docs: list = []
    response_data: dict = {}  