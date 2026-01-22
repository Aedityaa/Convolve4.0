"""
ResQ-Verify Qdrant Manager
Handles all Qdrant vector database operations
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, Range,
    SearchRequest, NamedVector
)
from typing import List, Dict, Any, Optional
import numpy as np
from datetime import datetime
import uuid

from src.config import QDRANT_CONFIG, COLLECTIONS, VECTOR_DIMS


class QdrantManager:
    """Manages all Qdrant vector database operations"""
    
    def __init__(self, use_local_mode=True):
        """
        Initialize Qdrant client
        
        Args:
            use_local_mode: If True, uses local disk storage. If False, connects to server.
        """
        if use_local_mode:
            # Local mode - no server needed
            self.client = QdrantClient(path=QDRANT_CONFIG["path"])
        else:
            # Server mode
            self.client = QdrantClient(
                host=QDRANT_CONFIG["host"],
                port=QDRANT_CONFIG["port"],
                prefer_grpc=QDRANT_CONFIG["prefer_grpc"]
            )
        
        self.collections = COLLECTIONS
        
    def initialize_collections(self):
        """Create all required collections with appropriate vector configurations"""
        
        # Historical Disasters - stores verified past disaster records
        self._create_collection(
            collection_name=self.collections["historical_disasters"],
            vectors_config={
                "text": VectorParams(size=VECTOR_DIMS["text"], distance=Distance.COSINE),
                "image": VectorParams(size=VECTOR_DIMS["image"], distance=Distance.COSINE)
            }
        )
        
        # Current Reports - stores incoming real-time reports
        self._create_collection(
            collection_name=self.collections["current_reports"],
            vectors_config={
                "text": VectorParams(size=VECTOR_DIMS["text"], distance=Distance.COSINE),
                "image": VectorParams(size=VECTOR_DIMS["image"], distance=Distance.COSINE)
            }
        )
        
        # Verified Incidents - stores clustered and verified incidents
        self._create_collection(
            collection_name=self.collections["verified_incidents"],
            vectors_config={
                "combined": VectorParams(size=VECTOR_DIMS["combined"], distance=Distance.COSINE)
            }
        )
        
        # Resource Bank - stores resource allocation history
        self._create_collection(
            collection_name=self.collections["resource_bank"],
            vectors_config={
                "text": VectorParams(size=VECTOR_DIMS["text"], distance=Distance.COSINE)
            }
        )
        
        print("✅ All Qdrant collections initialized successfully")
    
    def _create_collection(self, collection_name: str, vectors_config: dict):
        """Create a collection if it doesn't exist"""
        try:
            self.client.get_collection(collection_name)
            print(f"Collection '{collection_name}' already exists")
        except:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config
            )
            print(f"Created collection '{collection_name}'")
    
    def add_historical_disaster(
        self,
        text_vector: np.ndarray,
        image_vector: Optional[np.ndarray],
        metadata: Dict[str, Any]
    ) -> str:
        """Add a historical disaster record"""
        
        point_id = str(uuid.uuid4())
        vectors = {"text": text_vector.tolist()}
        
        if image_vector is not None:
            vectors["image"] = image_vector.tolist()
        
        # Add timestamp
        metadata["indexed_at"] = datetime.now().isoformat()
        
        self.client.upsert(
            collection_name=self.collections["historical_disasters"],
            points=[
                PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=metadata
                )
            ]
        )
        
        return point_id
    
    def add_current_report(
        self,
        text_vector: np.ndarray,
        image_vector: Optional[np.ndarray],
        metadata: Dict[str, Any]
    ) -> str:
        """Add a new disaster report"""
        
        point_id = str(uuid.uuid4())
        vectors = {"text": text_vector.tolist()}
        
        if image_vector is not None:
            vectors["image"] = image_vector.tolist()
        
        # Add metadata
        metadata["report_id"] = point_id
        metadata["received_at"] = datetime.now().isoformat()
        metadata["verified"] = False
        metadata["cluster_id"] = None
        
        self.client.upsert(
            collection_name=self.collections["current_reports"],
            points=[
                PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=metadata
                )
            ]
        )
        
        return point_id
    
    def search_similar_disasters(
        self,
        query_vector: np.ndarray,
        vector_name: str = "text",
        limit: int = 10,
        filters: Optional[Filter] = None,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar disasters using vector similarity
        
        Args:
            query_vector: The embedding vector to search with
            vector_name: Which vector to search ("text" or "image")
            limit: Maximum number of results
            filters: Optional Qdrant filters
            score_threshold: Minimum similarity score
        """
        
        results = self.client.search(
            collection_name=self.collections["historical_disasters"],
            query_vector=(vector_name, query_vector.tolist()),
            limit=limit,
            query_filter=filters,
            score_threshold=score_threshold
        )
        
        return [
            {
                "id": hit.id,
                "score": hit.score,
                "payload": hit.payload
            }
            for hit in results
        ]
    
    def search_current_reports(
        self,
        query_vector: np.ndarray,
        vector_name: str = "text",
        limit: int = 20,
        filters: Optional[Filter] = None
    ) -> List[Dict[str, Any]]:
        """Search current reports for clustering"""
        
        results = self.client.search(
            collection_name=self.collections["current_reports"],
            query_vector=(vector_name, query_vector.tolist()),
            limit=limit,
            query_filter=filters
        )
        
        return [
            {
                "id": hit.id,
                "score": hit.score,
                "payload": hit.payload
            }
            for hit in results
        ]
    
    def hybrid_search(
        self,
        text_vector: np.ndarray,
        image_vector: Optional[np.ndarray],
        disaster_type: Optional[str] = None,
        location: Optional[Dict[str, float]] = None,
        time_range: Optional[tuple] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining semantic similarity and metadata filtering
        
        Args:
            text_vector: Text embedding
            image_vector: Image embedding (optional)
            disaster_type: Filter by disaster type
            location: {"lat": float, "lon": float} for geographic filtering
            time_range: (start_timestamp, end_timestamp)
            limit: Maximum results
        """
        
        # Build filters
        conditions = []
        
        if disaster_type:
            conditions.append(
                FieldCondition(
                    key="disaster_type",
                    match=MatchValue(value=disaster_type)
                )
            )
        
        if time_range:
            start_time, end_time = time_range
            conditions.append(
                FieldCondition(
                    key="timestamp",
                    range=Range(
                        gte=start_time,
                        lte=end_time
                    )
                )
            )
        
        query_filter = Filter(must=conditions) if conditions else None
        
        # Search with text vector
        text_results = self.search_similar_disasters(
            query_vector=text_vector,
            vector_name="text",
            limit=limit,
            filters=query_filter
        )
        
        # If image vector provided, also search by image
        if image_vector is not None:
            image_results = self.search_similar_disasters(
                query_vector=image_vector,
                vector_name="image",
                limit=limit,
                filters=query_filter
            )
            
            # Combine and re-rank results
            all_results = self._merge_results(text_results, image_results, limit)
            return all_results
        
        return text_results
    
    def _merge_results(
        self,
        text_results: List[Dict],
        image_results: List[Dict],
        limit: int
    ) -> List[Dict]:
        """Merge and re-rank results from text and image searches"""
        
        # Create a dictionary to combine scores
        combined = {}
        
        for result in text_results:
            rid = result["id"]
            combined[rid] = {
                **result,
                "text_score": result["score"],
                "image_score": 0.0,
                "combined_score": result["score"] * 0.6  # Weight text more
            }
        
        for result in image_results:
            rid = result["id"]
            if rid in combined:
                combined[rid]["image_score"] = result["score"]
                combined[rid]["combined_score"] += result["score"] * 0.4
            else:
                combined[rid] = {
                    **result,
                    "text_score": 0.0,
                    "image_score": result["score"],
                    "combined_score": result["score"] * 0.4
                }
        
        # Sort by combined score
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x["combined_score"],
            reverse=True
        )
        
        return sorted_results[:limit]
    
    def update_report_status(
        self,
        report_id: str,
        verified: bool,
        cluster_id: Optional[str] = None,
        credibility_score: Optional[float] = None
    ):
        """Update the verification status of a report"""
        
        # Get current point
        point = self.client.retrieve(
            collection_name=self.collections["current_reports"],
            ids=[report_id]
        )[0]
        
        # Update payload
        payload = point.payload
        payload["verified"] = verified
        payload["verified_at"] = datetime.now().isoformat()
        
        if cluster_id:
            payload["cluster_id"] = cluster_id
        if credibility_score is not None:
            payload["credibility_score"] = credibility_score
        
        # Upsert with updated payload
        self.client.upsert(
            collection_name=self.collections["current_reports"],
            points=[
                PointStruct(
                    id=report_id,
                    vector=point.vector,
                    payload=payload
                )
            ]
        )
    
    def get_collection_stats(self) -> Dict[str, int]:
        """Get statistics for all collections"""
        
        stats = {}
        for name, collection in self.collections.items():
            try:
                info = self.client.get_collection(collection)
                stats[name] = info.points_count
            except:
                stats[name] = 0
        
        return stats
    
    def delete_old_reports(self, days: int = 30):
        """Delete reports older than specified days"""
        
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        
        # This would require scrolling through points and deleting
        # Implementation depends on specific use case
        print(f"Cleanup: Would delete reports older than {cutoff}")