import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from src.controllers.strapi_fetcher import fetch_all_content 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS  # ✅ Changement principal

# Charger les variables d'environnement au démarrage
load_dotenv() 

# Définition des constantes pour FAISS
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./faiss_index")  # Chemin par défaut


# --- Fonction Principale d'Indexation ---

def update_vector_store():
    """
    1. Récupère tous les documents de Strapi.
    2. Segmente les documents en petits morceaux (chunks).
    3. Vectorise les chunks à l'aide de HuggingFace Embeddings.
    4. Stocke les vecteurs dans FAISS.
    """
    print("Début de la synchronisation et de l'indexation de la base de connaissances Strapi...")
    
    # 1. Récupération des Documents LangChain
    documents = fetch_all_content() 
    
    if not documents:
        print("Aucun document n'a été récupéré de Strapi. Indexation annulée.")
        return

    print(f"Total de {len(documents)} documents agrégés (Services, Blogs, Partenaires).")

    # 2. Segmentation du Texte (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200, 
        separators=["\n\n", "\n", " ", ""]  # Ordre de tentative de découpe
    )

    # Applique la segmentation à tous les documents
    chunks = text_splitter.split_documents(documents)
    print(f"Documents segmentés en {len(chunks)} morceaux (chunks) pour l'indexation.")

    # 3. Définition du Modèle de Vectorisation (Embedding Model)
    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # 4. Stockage dans FAISS
    print(f"Démarrage de la vectorisation et du stockage dans : {FAISS_INDEX_PATH}...")
    
    # ✅ Créer le VectorStore FAISS depuis les documents
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    # ✅ Sauvegarder l'index FAISS sur le disque
    vector_store.save_local(FAISS_INDEX_PATH)
    
    print(f"✅ Indexation terminée avec succès ! Index sauvegardé dans : {FAISS_INDEX_PATH}")
    
    return vector_store


# --- Fonction pour Charger l'Index Existant ---

def load_vector_store():
    """
    Charge un index FAISS existant depuis le disque.
    Utile pour les requêtes sans ré-indexer.
    """
    if not os.path.exists(FAISS_INDEX_PATH):
        print(f"⚠️ Aucun index FAISS trouvé dans {FAISS_INDEX_PATH}")
        print("Veuillez d'abord exécuter update_vector_store() pour créer l'index.")
        return None
    
    print(f"Chargement de l'index FAISS depuis : {FAISS_INDEX_PATH}...")
    
    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    )
    
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True  # Nécessaire pour charger l'index
    )
    
    print("✅ Index FAISS chargé avec succès !")
    return vector_store


# --- Fonction de Recherche (Exemple) ---

def search_documents(query: str, k: int = 5):
    """
    Recherche les documents les plus pertinents pour une requête.
    
    Args:
        query: La question ou requête de recherche
        k: Nombre de résultats à retourner
    
    Returns:
        Liste des documents pertinents
    """
    vector_store = load_vector_store()
    
    if vector_store is None:
        return []
    
    print(f"\n🔍 Recherche pour : '{query}'")
    results = vector_store.similarity_search(query, k=k)
    
    print(f"📄 {len(results)} résultats trouvés :\n")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content[:200]}...")
        print(f"   Metadata: {doc.metadata}\n")
    
    return results


# --- Fonction de Recherche avec Scores ---

def search_with_scores(query: str, k: int = 5):
    """
    Recherche avec scores de similarité.
    """
    vector_store = load_vector_store()
    
    if vector_store is None:
        return []
    
    print(f"\n🔍 Recherche avec scores pour : '{query}'")
    results = vector_store.similarity_search_with_score(query, k=k)
    
    print(f"📄 {len(results)} résultats trouvés :\n")
    for i, (doc, score) in enumerate(results, 1):
        print(f"{i}. Score: {score:.4f}")
        print(f"   {doc.page_content[:200]}...")
        print(f"   Metadata: {doc.metadata}\n")
    
    return results


# Exécution principale
if __name__ == "__main__":
    # Créer ou mettre à jour l'index
    update_vector_store()
    
    # Exemple d'utilisation de la recherche
    # search_documents("Quels sont vos services ?", k=3)