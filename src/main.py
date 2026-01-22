"""
ResQ-Verify Main Entry Point
Complete disaster intelligence and rumor control system
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional
import logging

from config import LOG_CONFIG, SAMPLE_DATA
from qdrant_manager import QdrantManager
from embeddings import EmbeddingManager, MetadataExtractor
from verification import VerificationEngine
from clustering import ClusteringEngine
from resources import ResourceRecommender
from privacy import PrivacyProtector


# Setup logging
try:
    # On Windows, configure std streams to UTF-8 so emoji/log messages don't raise
    # UnicodeEncodeError when writing to the console.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    # reconfigure may not be available in some environments; ignore if it fails
    pass

logging.basicConfig(
    level=LOG_CONFIG["level"],
    format=LOG_CONFIG["format"],
    handlers=[
        logging.FileHandler(LOG_CONFIG["file"]),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ResQVerifySystem:
    """Main ResQ-Verify system orchestrator"""
    
    def __init__(self, use_local_mode: bool = True):
        """
        Initialize the complete system
        
        Args:
            use_local_mode: Use local Qdrant storage (no server needed)
        """
        logger.info("🚀 Initializing ResQ-Verify System...")
        
        # Initialize core components
        self.qdrant = QdrantManager(use_local_mode=use_local_mode)
        self.embedder = EmbeddingManager()
        self.metadata_extractor = MetadataExtractor()
        self.privacy = PrivacyProtector()
        
        # Initialize engines
        self.verifier = VerificationEngine(self.qdrant, self.embedder)
        self.clusterer = ClusteringEngine(self.qdrant, self.embedder)
        self.recommender = ResourceRecommender(self.qdrant, self.embedder)
        
        logger.info("✅ ResQ-Verify System initialized successfully")
    
    def initialize_database(self):
        """Initialize Qdrant collections"""
        logger.info("📊 Initializing database collections...")
        self.qdrant.initialize_collections()
    
    def load_historical_data(self, data_path: Optional[Path] = None):
        """
        Load historical disaster data into Qdrant
        
        Args:
            data_path: Path to historical disaster JSON file
        """
        if data_path is None:
            data_path = SAMPLE_DATA["historical_disasters"]
        
        # Create sample data if file doesn't exist OR is empty
        if not data_path.exists() or data_path.stat().st_size == 0:
            logger.warning(f"Historical data file not found or empty: {data_path}")
            logger.info("Creating sample historical data...")
            self._create_sample_historical_data(data_path)
        
        logger.info(f"📚 Loading historical disaster data from {data_path}...")
        
        # Open with UTF-8 and handle empty / malformed JSON gracefully.
        with open(data_path, 'r', encoding='utf-8') as f:
            try:
                historical_data = json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Historical data file is empty or malformed: {data_path}. Using empty dataset.")
                historical_data = []

        # Ensure we have a list to iterate over
        if not isinstance(historical_data, list):
            logger.warning(f"Historical data format unexpected (not a list): {data_path}. Converting to empty list.")
            historical_data = []
        
        count = 0
        for disaster in historical_data:
            # Generate embeddings
            text_embedding = self.embedder.encode_text(disaster["description"])[0]
            
            # Add to Qdrant
            self.qdrant.add_historical_disaster(
                text_vector=text_embedding,
                image_vector=None,  # Would include image embeddings if available
                metadata={
                    "disaster_type": disaster.get("type", "unknown"),
                    "location": disaster.get("location", "unknown"),
                    "timestamp": disaster.get("timestamp"),
                    "description": disaster["description"],
                    "severity": disaster.get("severity", 0),
                    "resources_deployed": disaster.get("resources", {})
                }
            )
            count += 1
        
        logger.info(f"✅ Loaded {count} historical disaster records")
    
    def _create_sample_historical_data(self, output_path: Path):
        """Create sample historical disaster data"""
        
        sample_disasters = [
            {
                "type": "earthquake",
                "location": "San Francisco, CA",
                "timestamp": "2023-03-15T14:30:00Z",
                "description": "Magnitude 6.5 earthquake struck downtown area. Multiple building collapses reported. Emergency services responding to trapped victims.",
                "severity": 4,
                "resources": {
                    "search_rescue": 5,
                    "medical_team": 3,
                    "medical_supplies": 10
                }
            },
            {
                "type": "flood",
                "location": "Houston, TX",
                "timestamp": "2023-08-22T08:15:00Z",
                "description": "Severe flooding due to tropical storm. Water levels rising rapidly. Multiple neighborhoods evacuated. Roads impassable.",
                "severity": 3,
                "resources": {
                    "evacuation_vehicle": 6,
                    "food_water": 15,
                    "shelter": 4
                }
            },
            {
                "type": "wildfire",
                "location": "Los Angeles County, CA",
                "timestamp": "2023-07-10T16:45:00Z",
                "description": "Fast-moving wildfire threatening residential areas. Mandatory evacuation orders issued. Air quality hazardous.",
                "severity": 4,
                "resources": {
                    "evacuation_vehicle": 8,
                    "shelter": 5,
                    "medical_team": 2
                }
            }
        ]
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(sample_disasters, f, indent=2)
        
        logger.info(f"Created sample data at {output_path}")
    
    def process_report(
        self,
        text: str,
        image_path: Optional[str] = None,
        location: Optional[dict] = None
    ) -> dict:
        """
        Process a complete disaster report
        
        Args:
            text: Report text
            image_path: Optional path to image
            location: Optional {"lat": float, "lon": float}
            
        Returns:
            Complete analysis result
        """
        logger.info("🔍 Processing new disaster report...")
        
        # Step 1: Verify report
        verification_result = self.verifier.verify_report(
            text=text,
            image=image_path,
            location=location
        )
        
        # Step 2: Extract metadata and generate embeddings
        disaster_type = self.metadata_extractor.extract_disaster_type(text)
        severity = self.metadata_extractor.extract_severity_indicators(text)
        
        embeddings = self.embedder.encode_multimodal(text, image_path)
        
        # Step 3: Add to current reports
        report_id = self.qdrant.add_current_report(
            text_vector=embeddings["text"],
            image_vector=embeddings.get("image"),
            metadata={
                "text": text,
                "disaster_type": disaster_type,
                "location": location,
                "severity_indicators": severity,
                "credibility_score": verification_result["credibility_score"]
            }
        )
        
        # Step 4: Cluster with similar reports
        cluster_result = self.clusterer.cluster_reports(
            new_report={
                "disaster_type": disaster_type,
                "location": location,
                "severity_indicators": severity
            },
            text_embedding=embeddings["text"],
            image_embedding=embeddings.get("image")
        )
        
        # Step 5: Update report with cluster assignment
        self.qdrant.update_report_status(
            report_id=report_id,
            verified=True,
            cluster_id=cluster_result["cluster_id"],
            credibility_score=verification_result["credibility_score"]
        )
        
        # Step 6: Generate resource recommendations
        incident_info = {
            "cluster_id": cluster_result["cluster_id"],
            "disaster_type": disaster_type,
            "severity_level": sum(severity.values()),
            "report_count": cluster_result["report_count"],
            "description": text
        }
        
        resource_result = self.recommender.recommend_resources(
            incident=incident_info,
            text_embedding=embeddings["text"]
        )
        
        # Compile complete result
        complete_result = {
            "report_id": report_id,
            "verification": verification_result,
            "clustering": cluster_result,
            "resources": resource_result,
            "system_recommendation": self._generate_system_recommendation(
                verification_result,
                cluster_result,
                resource_result
            )
        }
        
        logger.info(f"✅ Report processed: {report_id}")
        logger.info(f"   Credibility: {verification_result['credibility_level']}")
        logger.info(f"   Cluster: {cluster_result['cluster_id']}")
        logger.info(f"   Resources recommended: {len(resource_result['recommendations'])}")
        
        return complete_result
    
    def _generate_system_recommendation(
        self,
        verification: dict,
        clustering: dict,
        resources: dict
    ) -> str:
        """Generate human-readable system recommendation"""
        
        if verification["credibility_level"] == "VERY_LOW":
            return "⚠️ LOW CREDIBILITY: This report requires manual verification before resource deployment."
        
        if verification["recycled_content_detected"]:
            return "⚠️ MISINFORMATION DETECTED: This report contains recycled imagery from past disasters."
        
        if clustering["is_new"]:
            if verification["credibility_level"] == "HIGH":
                return f"🚨 NEW INCIDENT: High-credibility report. Immediate response recommended."
            else:
                return "⚠️ NEW REPORT: Monitor situation and await corroborating reports."
        else:
            return f"📍 EXISTING INCIDENT: Report added to cluster {clustering['cluster_id']} ({clustering['report_count']} reports)."
    
    def get_system_statistics(self) -> dict:
        """Get system statistics"""
        return {
            "collections": self.qdrant.get_collection_stats(),
            "active_clusters": len(self.clusterer.get_active_clusters(min_report_count=1))
        }


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(description="ResQ-Verify Disaster Intelligence System")
    parser.add_argument("--init", action="store_true", help="Initialize system and database")
    parser.add_argument("--download-data", action="store_true", help="Download historical disaster data (10k-20k records)")
    parser.add_argument("--count", type=int, default=15000, help="Number of disaster records to download (default: 15000)")
    parser.add_argument("--load-data", type=str, help="Load historical disaster data")
    parser.add_argument("--verify-report", type=str, help="Verify a disaster report (JSON file)")
    parser.add_argument("--image", type=str, help="Image file for report verification")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")

    args = parser.parse_args()
    
    # Handle data download command (no system initialization needed)
    if args.download_data:
        from data_downloader import download_historical_data
        print("\n" + "="*70)
        print("ResQ-Verify Historical Data Downloader")
        print("="*70)
        print(f"Downloading {args.count} disaster records from public APIs...")
        print("This may take several minutes...\n")

        count = download_historical_data(target_count=args.count)

        print("\n" + "="*70)
        print(f"✅ Successfully downloaded {count} disaster records!")
        print(f"✅ Saved to: {SAMPLE_DATA['historical_disasters']}")
        print("\nNext steps:")
        print("  1. Initialize the system: python src/main.py --init")
        print("  2. Start the API server: python src/api.py")
        print("="*70)
        return

    # Initialize system
    system = ResQVerifySystem(use_local_mode=True)

    if args.init:
        print("Initializing ResQ-Verify System...")
        system.initialize_database()
        system.load_historical_data()
        print("✅ System initialized successfully")
        return

    if args.load_data:
        system.load_historical_data(Path(args.load_data))
        return
    
    if args.verify_report:
        with open(args.verify_report, 'r') as f:
            report_data = json.load(f)
        
        result = system.process_report(
            text=report_data["text"],
            image_path=args.image,
            location=report_data.get("location")
        )
        
        print("\n" + "="*60)
        print("VERIFICATION RESULT")
        print("="*60)
        print(json.dumps(result, indent=2, default=str))
        return
    
    if args.stats:
        stats = system.get_system_statistics()
        print("\n" + "="*60)
        print("SYSTEM STATISTICS")
        print("="*60)
        print(json.dumps(stats, indent=2))
        return
    
    parser.print_help()


if __name__ == "__main__":
    main()