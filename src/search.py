import os #lets you read environment variables for configuration.
from sentence_transformers import SentenceTransformer  #loads the embedding model to convert text into vectors.
from qdrant_client import QdrantClient #allows you to connect and interact with the Qdrant vector database.

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_documents")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
#gets the embedding model name from enviornment variable
client = QdrantClient(url=QDRANT_URL) # connection create
embed_model = SentenceTransformer(EMBEDDING_MODEL)
#loads transformer for convert tetxt
def search_collection(query: str, top_k:int = 4): #text search and most relevtn result
    qvec = embed_model.encode([query])[0].tolist()
    #generate embedding for search query extract vector from list and convert numpy to list
    hits = client.search( #sends vector to quadrant fond closest match
        collection_name=COLLECTION_NAME, 
        query_vector=qvec,
        limit=top_k,
        with_payload=True # tells q to return stored meta
    )
    # Each hit: .id, .score, .payload
    return hits

