"""
ResQ-Verify Resource Recommendation System
Provides evidence-based resource deployment suggestions
"""

import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.qdrant_manager import QdrantManager
from src.embeddings import EmbeddingManager
from src.config import RESOURCE_TYPES


class ResourceRecommender:
    """Recommends resources based on incident analysis and historical data"""
    
    def __init__(self, qdrant_manager: QdrantManager, embedding_manager: EmbeddingManager):
        """
        Initialize resource recommender
        
        Args:
            qdrant_manager: Qdrant database manager
            embedding_manager: Embedding generation manager
        """
        self.qdrant = qdrant_manager
        self.embedder = embedding_manager
        
    def recommend_resources(
        self,
        incident: Dict[str, Any],
        text_embedding: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Recommend resources for an incident
        
        Args:
            incident: Incident/cluster information
            text_embedding: Optional text embedding for similarity search
            
        Returns:
            Resource recommendations with evidence
        """
        
        # If no embedding provided, generate from incident description
        if text_embedding is None and "description" in incident:
            text_embedding = self.embedder.encode_text(incident["description"])[0]
        
        # Search for similar historical incidents
        similar_incidents = self._find_similar_incidents(
            disaster_type=incident.get("disaster_type"),
            severity=incident.get("severity_level", 0),
            text_embedding=text_embedding
        )
        
        # Analyze resource patterns from history
        resource_patterns = self._analyze_resource_patterns(similar_incidents)
        
        # Generate base recommendations
        base_recommendations = self._generate_base_recommendations(
            disaster_type=incident.get("disaster_type"),
            severity=incident.get("severity_level", 0),
            report_count=incident.get("report_count", 1)
        )
        
        # Merge with historical patterns
        final_recommendations = self._merge_recommendations(
            base_recommendations,
            resource_patterns
        )
        
        # Prioritize recommendations
        prioritized = self._prioritize_resources(
            final_recommendations,
            incident
        )
        
        return {
            "incident_id": incident.get("cluster_id", "unknown"),
            "disaster_type": incident.get("disaster_type"),
            "severity_level": incident.get("severity_level", 0),
            "recommendations": prioritized,
            "evidence": self._generate_evidence(similar_incidents, resource_patterns),
            "similar_historical_cases": len(similar_incidents),
            "generated_at": datetime.now().isoformat()
        }
    
    def _find_similar_incidents(
        self,
        disaster_type: str,
        severity: int,
        text_embedding: Optional[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """Find similar historical incidents"""
        
        # Search historical disasters
        if text_embedding is not None:
            results = self.qdrant.search_similar_disasters(
                query_vector=text_embedding,
                vector_name="text",
                limit=20
            )
        else:
            # Fallback to metadata filtering
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            filter_conditions = []
            if disaster_type and disaster_type != "other":
                filter_conditions.append(
                    FieldCondition(
                        key="disaster_type",
                        match=MatchValue(value=disaster_type)
                    )
                )
            
            # Simple scroll without vector search
            results, _ = self.qdrant.client.scroll(
                collection_name=self.qdrant.collections["historical_disasters"],
                scroll_filter=Filter(must=filter_conditions) if filter_conditions else None,
                limit=20
            )
            
            results = [{"payload": point.payload, "score": 0.5} for point in results]
        
        return results
    
    def _analyze_resource_patterns(
        self,
        similar_incidents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze what resources were used in similar incidents"""
        
        resource_counts = {resource: 0 for resource in RESOURCE_TYPES}
        resource_quantities = {resource: [] for resource in RESOURCE_TYPES}
        total_incidents = len(similar_incidents)
        
        for incident in similar_incidents:
            payload = incident.get("payload", {})
            resources = payload.get("resources_deployed", {})
            
            for resource_type, quantity in resources.items():
                if resource_type in resource_counts:
                    resource_counts[resource_type] += 1
                    resource_quantities[resource_type].append(quantity)
        
        # Calculate patterns
        patterns = {}
        for resource_type in RESOURCE_TYPES:
            if resource_counts[resource_type] > 0:
                patterns[resource_type] = {
                    "frequency": resource_counts[resource_type] / max(total_incidents, 1),
                    "avg_quantity": np.mean(resource_quantities[resource_type]) if resource_quantities[resource_type] else 0,
                    "max_quantity": max(resource_quantities[resource_type]) if resource_quantities[resource_type] else 0
                }
        
        return patterns
    
    def _generate_base_recommendations(
        self,
        disaster_type: str,
        severity: int,
        report_count: int
    ) -> List[Dict[str, Any]]:
        """Generate base resource recommendations based on disaster type"""
        
        recommendations = []
        
        # Base resource templates by disaster type
        disaster_resources = {
            "earthquake": [
                {"type": "search_rescue", "base_quantity": 3, "urgency": "critical"},
                {"type": "medical_team", "base_quantity": 2, "urgency": "critical"},
                {"type": "medical_supplies", "base_quantity": 5, "urgency": "high"},
                {"type": "shelter", "base_quantity": 2, "urgency": "high"},
                {"type": "food_water", "base_quantity": 10, "urgency": "medium"}
            ],
            "flood": [
                {"type": "evacuation_vehicle", "base_quantity": 4, "urgency": "critical"},
                {"type": "search_rescue", "base_quantity": 3, "urgency": "critical"},
                {"type": "food_water", "base_quantity": 8, "urgency": "high"},
                {"type": "medical_team", "base_quantity": 2, "urgency": "high"},
                {"type": "shelter", "base_quantity": 3, "urgency": "high"}
            ],
            "wildfire": [
                {"type": "evacuation_vehicle", "base_quantity": 5, "urgency": "critical"},
                {"type": "medical_team", "base_quantity": 2, "urgency": "high"},
                {"type": "shelter", "base_quantity": 3, "urgency": "high"},
                {"type": "food_water", "base_quantity": 6, "urgency": "medium"}
            ],
            "building_collapse": [
                {"type": "search_rescue", "base_quantity": 4, "urgency": "critical"},
                {"type": "medical_team", "base_quantity": 3, "urgency": "critical"},
                {"type": "medical_supplies", "base_quantity": 6, "urgency": "critical"},
                {"type": "communication_equipment", "base_quantity": 2, "urgency": "high"}
            ],
            "hurricane": [
                {"type": "evacuation_vehicle", "base_quantity": 6, "urgency": "critical"},
                {"type": "shelter", "base_quantity": 4, "urgency": "critical"},
                {"type": "food_water", "base_quantity": 12, "urgency": "high"},
                {"type": "medical_team", "base_quantity": 2, "urgency": "high"},
                {"type": "power_generator", "base_quantity": 3, "urgency": "medium"}
            ]
        }
        
        # Get base resources for disaster type
        base_resources = disaster_resources.get(disaster_type, [
            {"type": "medical_team", "base_quantity": 2, "urgency": "high"},
            {"type": "search_rescue", "base_quantity": 2, "urgency": "high"},
            {"type": "food_water", "base_quantity": 5, "urgency": "medium"}
        ])
        
        # Scale quantities based on severity and report count
        severity_multiplier = 1 + (severity / 5.0)  # 1.0 to 2.0
        report_multiplier = min(1 + (report_count / 10.0), 3.0)  # Up to 3x
        
        for resource in base_resources:
            scaled_quantity = int(
                resource["base_quantity"] * 
                severity_multiplier * 
                report_multiplier
            )
            
            recommendations.append({
                "resource_type": resource["type"],
                "quantity": max(scaled_quantity, 1),
                "urgency": resource["urgency"],
                "source": "base_template"
            })
        
        return recommendations
    
    def _merge_recommendations(
        self,
        base_recommendations: List[Dict[str, Any]],
        historical_patterns: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Merge base recommendations with historical patterns"""
        
        merged = {}
        
        # Start with base recommendations
        for rec in base_recommendations:
            merged[rec["resource_type"]] = rec
        
        # Adjust based on historical patterns
        for resource_type, pattern in historical_patterns.items():
            if pattern["frequency"] > 0.5:  # Used in >50% of similar cases
                if resource_type in merged:
                    # Adjust quantity based on historical average
                    historical_qty = int(pattern["avg_quantity"])
                    current_qty = merged[resource_type]["quantity"]
                    merged[resource_type]["quantity"] = max(
                        current_qty,
                        historical_qty
                    )
                    merged[resource_type]["historical_frequency"] = pattern["frequency"]
                else:
                    # Add resource not in base recommendations
                    merged[resource_type] = {
                        "resource_type": resource_type,
                        "quantity": int(pattern["avg_quantity"]),
                        "urgency": "medium",
                        "source": "historical_pattern",
                        "historical_frequency": pattern["frequency"]
                    }
        
        return list(merged.values())
    
    def _prioritize_resources(
        self,
        recommendations: List[Dict[str, Any]],
        incident: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Prioritize resources based on urgency and context"""
        
        urgency_scores = {
            "critical": 3,
            "high": 2,
            "medium": 1,
            "low": 0
        }
        
        for rec in recommendations:
            score = urgency_scores.get(rec.get("urgency", "medium"), 1)
            
            # Boost score for high-frequency historical resources
            if "historical_frequency" in rec:
                score += rec["historical_frequency"]
            
            rec["priority_score"] = score
        
        # Sort by priority
        recommendations.sort(key=lambda x: x["priority_score"], reverse=True)
        
        return recommendations
    
    def _generate_evidence(
        self,
        similar_incidents: List[Dict[str, Any]],
        resource_patterns: Dict[str, Any]
    ) -> List[str]:
        """Generate evidence for recommendations"""
        
        evidence = []
        
        if similar_incidents:
            evidence.append(
                f"Based on {len(similar_incidents)} similar historical incidents"
            )
        
        for resource_type, pattern in resource_patterns.items():
            if pattern["frequency"] > 0.7:
                evidence.append(
                    f"'{resource_type}' deployed in {pattern['frequency']:.0%} of similar cases "
                    f"(avg: {pattern['avg_quantity']:.0f} units)"
                )
        
        return evidence
    
    def log_resource_deployment(
        self,
        incident_id: str,
        resources: Dict[str, int],
        outcome: Optional[str] = None
    ):
        """
        Log actual resource deployment for future learning
        
        Args:
            incident_id: Incident identifier
            resources: Dictionary of resource_type -> quantity
            outcome: Optional outcome description
        """
        
        # This would be stored in the resource_bank collection
        # for future reference and learning
        
        deployment_record = {
            "incident_id": incident_id,
            "resources_deployed": resources,
            "deployment_time": datetime.now().isoformat(),
            "outcome": outcome
        }
        
        # Generate embedding from deployment description
        description = f"Deployed resources for incident {incident_id}: " + \
                     ", ".join([f"{qty} {rtype}" for rtype, qty in resources.items()])
        
        text_embedding = self.embedder.encode_text(description)[0]
        
        # Store in resource bank
        self.qdrant.client.upsert(
            collection_name=self.qdrant.collections["resource_bank"],
            points=[{
                "id": f"deploy-{incident_id}-{datetime.now().timestamp()}",
                "vector": {"text": text_embedding.tolist()},
                "payload": deployment_record
            }]
        )