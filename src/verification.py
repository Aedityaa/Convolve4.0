"""
ResQ-Verify Verification Engine
Detects misinformation by cross-referencing with historical disaster data
"""

import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

from src.qdrant_manager import QdrantManager
from src.embeddings import EmbeddingManager, MetadataExtractor
from src.privacy import PrivacyProtector
from src.config import VERIFICATION_THRESHOLDS


class VerificationEngine:
    """Handles disaster report verification and misinformation detection"""
    
    def __init__(self, qdrant_manager: QdrantManager, embedding_manager: EmbeddingManager):
        """
        Initialize verification engine
        
        Args:
            qdrant_manager: Qdrant database manager
            embedding_manager: Embedding generation manager
        """
        self.qdrant = qdrant_manager
        self.embedder = embedding_manager
        self.metadata_extractor = MetadataExtractor()
        self.privacy = PrivacyProtector()
        
    def verify_report(
        self,
        text: str,
        image: Optional[Any] = None,
        location: Optional[Dict[str, float]] = None,
        timestamp: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Verify a disaster report against historical data
        
        Args:
            text: Report text description
            image: Optional image (path, PIL Image, or bytes)
            location: Optional {"lat": float, "lon": float}
            timestamp: ISO format timestamp (defaults to now)
            
        Returns:
            Verification result with credibility score and evidence
        """
        
        # Step 1: Privacy protection
        privacy_result = self.privacy.process_report(text, image)
        anonymized_text = privacy_result["anonymized_text"]
        anonymized_image = privacy_result.get("anonymized_image")
        
        # Step 2: Extract metadata
        disaster_type = self.metadata_extractor.extract_disaster_type(text)
        severity = self.metadata_extractor.extract_severity_indicators(text)
        
        # Step 3: Generate embeddings
        embeddings = self.embedder.encode_multimodal(
            text=anonymized_text,
            image=anonymized_image if image is not None else None
        )
        
        # Step 4: Search historical disasters
        historical_matches = self._search_historical_disasters(
            text_embedding=embeddings["text"],
            image_embedding=embeddings.get("image"),
            disaster_type=disaster_type,
            location=location
        )
        
        # Step 5: Detect recycled content
        recycled_content = self._detect_recycled_content(
            image_embedding=embeddings.get("image"),
            historical_matches=historical_matches
        )
        
        # Step 6: Calculate credibility score
        credibility_score, credibility_factors = self._calculate_credibility(
            historical_matches=historical_matches,
            recycled_content=recycled_content,
            severity=severity,
            has_image=image is not None
        )
        
        # Step 7: Generate verification evidence
        evidence = self._generate_evidence(
            historical_matches=historical_matches,
            recycled_content=recycled_content,
            credibility_factors=credibility_factors
        )
        
        # Compile result
        result = {
            "credibility_score": credibility_score,
            "credibility_level": self._get_credibility_level(credibility_score),
            "disaster_type": disaster_type,
            "severity_indicators": severity,
            "recycled_content_detected": len(recycled_content) > 0,
            "recycled_content": recycled_content,
            "evidence": evidence,
            "historical_matches": historical_matches[:3],  # Top 3 matches
            "privacy_protection": self.privacy.get_privacy_summary(privacy_result),
            "verified_at": datetime.now().isoformat()
        }
        
        return result
    
    def _search_historical_disasters(
        self,
        text_embedding: np.ndarray,
        image_embedding: Optional[np.ndarray],
        disaster_type: str,
        location: Optional[Dict[str, float]]
    ) -> List[Dict[str, Any]]:
        """Search for similar historical disasters"""
        
        # Perform hybrid search
        results = self.qdrant.hybrid_search(
            text_vector=text_embedding,
            image_vector=image_embedding,
            disaster_type=disaster_type if disaster_type != "other" else None,
            location=location,
            limit=10
        )
        
        return results
    
    def _detect_recycled_content(
        self,
        image_embedding: Optional[np.ndarray],
        historical_matches: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Detect if images are recycled from past disasters
        
        Args:
            image_embedding: Current report image embedding
            historical_matches: Historical disaster matches
            
        Returns:
            List of suspected recycled content
        """
        if image_embedding is None:
            return []
        
        recycled = []
        threshold = VERIFICATION_THRESHOLDS["similarity_match"]
        
        for match in historical_matches:
            # Check if image similarity is suspiciously high
            if "image_score" in match and match["image_score"] > threshold:
                payload = match["payload"]
                
                # Check if this is from a different time/location
                time_diff = self._calculate_time_difference(
                    payload.get("timestamp")
                )
                
                # If image is very similar but from a different disaster
                if time_diff and time_diff > 30:  # More than 30 days ago
                    recycled.append({
                        "similarity_score": match["image_score"],
                        "original_disaster": payload.get("disaster_type", "unknown"),
                        "original_location": payload.get("location", "unknown"),
                        "original_date": payload.get("timestamp", "unknown"),
                        "days_ago": time_diff
                    })
        
        return recycled
    
    def _calculate_time_difference(self, timestamp_str: Optional[str]) -> Optional[int]:
        """Calculate days between timestamp and now"""
        if not timestamp_str:
            return None
        
        try:
            timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
            diff = datetime.now() - timestamp.replace(tzinfo=None)
            return diff.days
        except:
            return None
    
    def _calculate_credibility(
        self,
        historical_matches: List[Dict[str, Any]],
        recycled_content: List[Dict[str, Any]],
        severity: Dict[str, bool],
        has_image: bool
    ) -> tuple:
        """
        Calculate credibility score based on multiple factors
        
        Returns:
            (credibility_score, credibility_factors)
        """
        score = 0.5  # Start at neutral
        factors = []
        
        # Factor 1: Recycled content (major red flag)
        if recycled_content:
            score -= 0.3
            factors.append({
                "factor": "recycled_content",
                "impact": -0.3,
                "reason": f"Image matches {len(recycled_content)} past disaster(s)"
            })
        
        # Factor 2: Historical similarity
        if historical_matches:
            top_match = historical_matches[0]
            similarity = top_match.get("combined_score", top_match.get("score", 0))
            
            if similarity > 0.9:
                # Very high similarity might indicate recycled text too
                score -= 0.15
                factors.append({
                    "factor": "high_text_similarity",
                    "impact": -0.15,
                    "reason": "Text very similar to past reports"
                })
            elif similarity > 0.7:
                # Moderate similarity is normal for similar disaster types
                score += 0.1
                factors.append({
                    "factor": "similar_past_events",
                    "impact": 0.1,
                    "reason": "Consistent with similar past disasters"
                })
        
        # Factor 3: Has image (images increase credibility if not recycled)
        if has_image and not recycled_content:
            score += 0.2
            factors.append({
                "factor": "has_image",
                "impact": 0.2,
                "reason": "Report includes original imagery"
            })
        
        # Factor 4: Severity indicators
        if severity.get("urgent"):
            score += 0.05
            factors.append({
                "factor": "urgency",
                "impact": 0.05,
                "reason": "Contains urgent language"
            })
        
        if severity.get("casualties_mentioned") or severity.get("injuries_mentioned"):
            score += 0.05
            factors.append({
                "factor": "casualties",
                "impact": 0.05,
                "reason": "Reports casualties/injuries"
            })
        
        # Factor 5: Consistency with disaster type
        # (Would require more sophisticated analysis)
        
        # Clamp score between 0 and 1
        score = max(0.0, min(1.0, score))
        
        return score, factors
    
    def _get_credibility_level(self, score: float) -> str:
        """Convert numeric score to credibility level"""
        if score >= VERIFICATION_THRESHOLDS["high_credibility"]:
            return "HIGH"
        elif score >= VERIFICATION_THRESHOLDS["medium_credibility"]:
            return "MEDIUM"
        elif score >= VERIFICATION_THRESHOLDS["low_credibility"]:
            return "LOW"
        else:
            return "VERY_LOW"
    
    def _generate_evidence(
        self,
        historical_matches: List[Dict[str, Any]],
        recycled_content: List[Dict[str, Any]],
        credibility_factors: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate human-readable evidence for verification decision"""
        
        evidence = []
        
        # Evidence from recycled content
        for recycled in recycled_content:
            evidence.append(
                f"⚠️ Image {recycled['similarity_score']:.0%} similar to "
                f"{recycled['original_disaster']} from {recycled['days_ago']} days ago "
                f"at {recycled['original_location']}"
            )
        
        # Evidence from credibility factors
        for factor in credibility_factors:
            if factor["impact"] < 0:
                emoji = "⚠️"
            elif factor["impact"] > 0:
                emoji = "✅"
            else:
                emoji = "ℹ️"
            
            evidence.append(f"{emoji} {factor['reason']}")
        
        # Evidence from historical matches
        if historical_matches:
            top_match = historical_matches[0]
            payload = top_match["payload"]
            similarity = top_match.get("combined_score", top_match.get("score", 0))
            
            evidence.append(
                f"ℹ️ {similarity:.0%} similar to verified {payload.get('disaster_type', 'disaster')} "
                f"at {payload.get('location', 'unknown location')}"
            )
        
        return evidence


class BatchVerifier:
    """Handles batch verification of multiple reports"""
    
    def __init__(self, verification_engine: VerificationEngine):
        self.engine = verification_engine
    
    def verify_batch(
        self,
        reports: List[Dict[str, Any]],
        max_workers: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Verify multiple reports
        
        Args:
            reports: List of report dictionaries
            max_workers: Number of parallel workers
            
        Returns:
            List of verification results
        """
        results = []
        
        for report in reports:
            result = self.engine.verify_report(
                text=report["text"],
                image=report.get("image"),
                location=report.get("location"),
                timestamp=report.get("timestamp")
            )
            
            result["report_id"] = report.get("id", "unknown")
            results.append(result)
        
        return results
    
    def generate_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics for batch verification"""
        
        total = len(results)
        high_cred = sum(1 for r in results if r["credibility_level"] == "HIGH")
        medium_cred = sum(1 for r in results if r["credibility_level"] == "MEDIUM")
        low_cred = sum(1 for r in results if r["credibility_level"] == "LOW")
        very_low = sum(1 for r in results if r["credibility_level"] == "VERY_LOW")
        recycled = sum(1 for r in results if r["recycled_content_detected"])
        
        return {
            "total_reports": total,
            "high_credibility": high_cred,
            "medium_credibility": medium_cred,
            "low_credibility": low_cred,
            "very_low_credibility": very_low,
            "recycled_content_detected": recycled,
            "recycled_percentage": (recycled / total * 100) if total > 0 else 0
        }