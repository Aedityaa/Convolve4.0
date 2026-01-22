"""
ResQ-Verify Clustering Engine
Groups related disaster reports into coherent incidents
"""

import numpy as np
from typing import List, Dict, Any, Optional, Set
from datetime import datetime, timedelta
from geopy.distance import geodesic
import uuid

from src.qdrant_manager import QdrantManager
from src.embeddings import EmbeddingManager
from src.config import VERIFICATION_THRESHOLDS, MEMORY_CONFIG


class ClusteringEngine:
    """Groups related disaster reports into incident clusters"""
    
    def __init__(self, qdrant_manager: QdrantManager, embedding_manager: EmbeddingManager):
        """
        Initialize clustering engine
        
        Args:
            qdrant_manager: Qdrant database manager
            embedding_manager: Embedding generation manager
        """
        self.qdrant = qdrant_manager
        self.embedder = embedding_manager
        self.active_clusters = {}  # In-memory cache of active clusters
        
    def cluster_reports(
        self,
        new_report: Dict[str, Any],
        text_embedding: np.ndarray,
        image_embedding: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Assign a report to an existing cluster or create a new one
        
        Args:
            new_report: Report metadata
            text_embedding: Text embedding vector
            image_embedding: Optional image embedding
            
        Returns:
            Cluster assignment result
        """
        
        # Search for similar recent reports
        similar_reports = self.qdrant.search_current_reports(
            query_vector=text_embedding,
            vector_name="text",
            limit=20
        )
        
        # Filter by time window (last 24 hours)
        recent_similar = self._filter_by_time_window(
            similar_reports,
            hours=24
        )
        
        # Filter by geographic proximity if location available
        if new_report.get("location"):
            recent_similar = self._filter_by_geographic_proximity(
                recent_similar,
                new_report["location"],
                radius_km=VERIFICATION_THRESHOLDS["geographic_radius_km"]
            )
        
        # Find best matching cluster
        cluster_id, cluster_info = self._find_best_cluster(
            new_report=new_report,
            similar_reports=recent_similar,
            text_embedding=text_embedding,
            image_embedding=image_embedding
        )
        
        if cluster_id is None:
            # Create new cluster
            cluster_id = self._create_new_cluster(
                new_report=new_report,
                text_embedding=text_embedding,
                image_embedding=image_embedding
            )
            cluster_info = {
                "cluster_id": cluster_id,
                "is_new": True,
                "report_count": 1,
                "confidence": 1.0
            }
        else:
            # Update existing cluster
            self._update_cluster(
                cluster_id=cluster_id,
                new_report=new_report,
                text_embedding=text_embedding,
                image_embedding=image_embedding
            )
            cluster_info["is_new"] = False
        
        return cluster_info
    
    def _filter_by_time_window(
        self,
        reports: List[Dict[str, Any]],
        hours: int = 24
    ) -> List[Dict[str, Any]]:
        """Filter reports within time window"""
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        filtered = []
        
        for report in reports:
            timestamp_str = report["payload"].get("received_at")
            if timestamp_str:
                try:
                    timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                    if timestamp.replace(tzinfo=None) > cutoff_time:
                        filtered.append(report)
                except:
                    continue
        
        return filtered
    
    def _filter_by_geographic_proximity(
        self,
        reports: List[Dict[str, Any]],
        location: Dict[str, float],
        radius_km: float
    ) -> List[Dict[str, Any]]:
        """Filter reports within geographic radius"""
        
        filtered = []
        query_coords = (location["lat"], location["lon"])
        
        for report in reports:
            report_location = report["payload"].get("location")
            if report_location:
                report_coords = (report_location["lat"], report_location["lon"])
                distance = geodesic(query_coords, report_coords).kilometers
                
                if distance <= radius_km:
                    report["_distance_km"] = distance
                    filtered.append(report)
        
        return filtered
    
    def _find_best_cluster(
        self,
        new_report: Dict[str, Any],
        similar_reports: List[Dict[str, Any]],
        text_embedding: np.ndarray,
        image_embedding: Optional[np.ndarray]
    ) -> tuple:
        """
        Find the best matching cluster for a report
        
        Returns:
            (cluster_id, cluster_info) or (None, None) if no match
        """
        
        if not similar_reports:
            return None, None
        
        # Group reports by cluster
        cluster_scores = {}
        
        for report in similar_reports:
            cluster_id = report["payload"].get("cluster_id")
            
            if cluster_id is None:
                continue
            
            similarity = report["score"]
            
            # Add distance bonus if available
            if "_distance_km" in report:
                distance_factor = 1.0 - (report["_distance_km"] / 50.0)  # 50km max
                distance_factor = max(0, distance_factor)
                similarity = similarity * 0.7 + distance_factor * 0.3
            
            if cluster_id not in cluster_scores:
                cluster_scores[cluster_id] = {
                    "max_similarity": similarity,
                    "avg_similarity": similarity,
                    "count": 1,
                    "reports": [report]
                }
            else:
                cluster_scores[cluster_id]["max_similarity"] = max(
                    cluster_scores[cluster_id]["max_similarity"],
                    similarity
                )
                cluster_scores[cluster_id]["avg_similarity"] = (
                    cluster_scores[cluster_id]["avg_similarity"] * 
                    cluster_scores[cluster_id]["count"] + similarity
                ) / (cluster_scores[cluster_id]["count"] + 1)
                cluster_scores[cluster_id]["count"] += 1
                cluster_scores[cluster_id]["reports"].append(report)
        
        if not cluster_scores:
            return None, None
        
        # Find best cluster based on average similarity
        best_cluster = max(
            cluster_scores.items(),
            key=lambda x: x[1]["avg_similarity"]
        )
        
        cluster_id, info = best_cluster
        threshold = VERIFICATION_THRESHOLDS["cluster_threshold"]
        
        # Only assign if similarity is above threshold
        if info["avg_similarity"] >= threshold:
            return cluster_id, {
                "cluster_id": cluster_id,
                "report_count": info["count"],
                "confidence": info["avg_similarity"]
            }
        
        return None, None
    
    def _create_new_cluster(
        self,
        new_report: Dict[str, Any],
        text_embedding: np.ndarray,
        image_embedding: Optional[np.ndarray]
    ) -> str:
        """Create a new incident cluster"""
        
        cluster_id = f"INC-{datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:8]}"
        
        # Combine embeddings for cluster representation
        if image_embedding is not None:
            cluster_embedding = self.embedder.combine_embeddings(
                text_embedding,
                image_embedding
            )
        else:
            # Pad text embedding to combined size
            cluster_embedding = np.concatenate([
                text_embedding,
                np.zeros(VERIFICATION_THRESHOLDS.get("image_dim", 512))
            ])
        
        # Store cluster in Qdrant
        cluster_metadata = {
            "cluster_id": cluster_id,
            "disaster_type": new_report.get("disaster_type", "unknown"),
            "location": new_report.get("location"),
            "created_at": datetime.now().isoformat(),
            "report_count": 1,
            "severity_level": self._estimate_severity(new_report),
            "status": "active"
        }
        
        self.qdrant.client.upsert(
            collection_name=self.qdrant.collections["verified_incidents"],
            points=[{
                "id": cluster_id,
                "vector": {"combined": cluster_embedding.tolist()},
                "payload": cluster_metadata
            }]
        )
        
        # Cache cluster
        self.active_clusters[cluster_id] = cluster_metadata
        
        return cluster_id
    
    def _update_cluster(
        self,
        cluster_id: str,
        new_report: Dict[str, Any],
        text_embedding: np.ndarray,
        image_embedding: Optional[np.ndarray]
    ):
        """Update an existing cluster with new information"""
        
        # Get current cluster
        try:
            cluster_points = self.qdrant.client.retrieve(
                collection_name=self.qdrant.collections["verified_incidents"],
                ids=[cluster_id]
            )
            
            if cluster_points:
                cluster_point = cluster_points[0]
                payload = cluster_point.payload
                
                # Update report count
                payload["report_count"] = payload.get("report_count", 0) + 1
                payload["last_updated"] = datetime.now().isoformat()
                
                # Update severity if new report indicates higher severity
                new_severity = self._estimate_severity(new_report)
                if new_severity > payload.get("severity_level", 0):
                    payload["severity_level"] = new_severity
                
                # Update cluster embedding (moving average)
                current_embedding = np.array(cluster_point.vector["combined"])
                if image_embedding is not None:
                    new_embedding = self.embedder.combine_embeddings(
                        text_embedding,
                        image_embedding
                    )
                else:
                    new_embedding = np.concatenate([
                        text_embedding,
                        np.zeros(512)
                    ])
                
                # Weighted average (favor recent reports)
                alpha = 0.3  # Weight for new report
                updated_embedding = (1 - alpha) * current_embedding + alpha * new_embedding
                updated_embedding = updated_embedding / np.linalg.norm(updated_embedding)
                
                # Update in Qdrant
                self.qdrant.client.upsert(
                    collection_name=self.qdrant.collections["verified_incidents"],
                    points=[{
                        "id": cluster_id,
                        "vector": {"combined": updated_embedding.tolist()},
                        "payload": payload
                    }]
                )
                
                # Update cache
                self.active_clusters[cluster_id] = payload
        
        except Exception as e:
            print(f"Error updating cluster {cluster_id}: {e}")
    
    def _estimate_severity(self, report: Dict[str, Any]) -> int:
        """
        Estimate severity level from report
        
        Returns:
            0-5 severity score
        """
        severity = 0
        
        severity_indicators = report.get("severity_indicators", {})
        
        if severity_indicators.get("casualties_mentioned"):
            severity += 3
        if severity_indicators.get("injuries_mentioned"):
            severity += 2
        if severity_indicators.get("large_scale"):
            severity += 1
        if severity_indicators.get("urgent"):
            severity += 1
        
        return min(severity, 5)
    
    def get_active_clusters(
        self,
        min_report_count: int = 2,
        disaster_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get all active incident clusters
        
        Args:
            min_report_count: Minimum reports in cluster
            disaster_type: Filter by disaster type
            
        Returns:
            List of cluster information
        """
        
        # Build filters
        from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
        
        conditions = [
            FieldCondition(
                key="status",
                match=MatchValue(value="active")
            ),
            FieldCondition(
                key="report_count",
                range=Range(gte=min_report_count)
            )
        ]
        
        if disaster_type:
            conditions.append(
                FieldCondition(
                    key="disaster_type",
                    match=MatchValue(value=disaster_type)
                )
            )
        
        # Scroll through all active clusters
        clusters = []
        offset = None
        
        while True:
            results, offset = self.qdrant.client.scroll(
                collection_name=self.qdrant.collections["verified_incidents"],
                scroll_filter=Filter(must=conditions),
                limit=100,
                offset=offset
            )
            
            for point in results:
                clusters.append({
                    "cluster_id": point.id,
                    **point.payload
                })
            
            if offset is None:
                break
        
        # Sort by severity and report count
        clusters.sort(
            key=lambda x: (x.get("severity_level", 0), x.get("report_count", 0)),
            reverse=True
        )
        
        return clusters
    
    def get_cluster_details(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific cluster"""
        
        try:
            cluster_points = self.qdrant.client.retrieve(
                collection_name=self.qdrant.collections["verified_incidents"],
                ids=[cluster_id]
            )
            
            if cluster_points:
                return cluster_points[0].payload
        except:
            pass
        
        return None