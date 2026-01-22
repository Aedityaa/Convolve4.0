"""
ResQ-Verify Configuration
System-wide constants and configuration parameters
"""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, CACHE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Qdrant Configuration
QDRANT_CONFIG = {
    "host": "localhost",
    "port": 6333,
    "prefer_grpc": False,
    # For local mode without server:
    "path": str(CACHE_DIR / "qdrant_storage"),
    "use_memory": False  # Set to True for pure in-memory mode
}

# Collection names
COLLECTIONS = {
    "historical_disasters": "historical_disasters",
    "current_reports": "current_reports",
    "verified_incidents": "verified_incidents",
    "resource_bank": "resource_bank"
}

# Embedding Models
EMBEDDING_MODELS = {
    "text": "sentence-transformers/all-MiniLM-L6-v2",  # 384 dimensions
    "clip": "openai/clip-vit-base-patch32"  # 512 dimensions for images
}

# Vector dimensions
VECTOR_DIMS = {
    "text": 384,
    "image": 512,
    "combined": 896  # text + image concatenated
}

# Verification thresholds
VERIFICATION_THRESHOLDS = {
    "high_credibility": 0.75,
    "medium_credibility": 0.50,
    "low_credibility": 0.30,
    "similarity_match": 0.85,  # For detecting recycled content
    "cluster_threshold": 0.70,  # For grouping related reports
    "geographic_radius_km": 50  # For location-based clustering
}

# Privacy settings
PRIVACY_CONFIG = {
    "blur_faces": True,
    "blur_kernel_size": (99, 99),
    "anonymize_pii": True,
    "pii_types": ["PERSON", "GPE", "ORG", "PHONE", "EMAIL"],
    "replacement_token": "[REDACTED]"
}

# Resource types
RESOURCE_TYPES = [
    "medical_team",
    "search_rescue",
    "food_water",
    "shelter",
    "evacuation_vehicle",
    "communication_equipment",
    "power_generator",
    "medical_supplies"
]

# Disaster types
DISASTER_TYPES = [
    "earthquake",
    "flood",
    "hurricane",
    "wildfire",
    "tornado",
    "tsunami",
    "landslide",
    "explosion",
    "building_collapse",
    "other"
]

# API Configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "max_upload_size": 10 * 1024 * 1024,  # 10MB
    "cors_origins": ["*"]
}

# Logging
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": str(BASE_DIR / "resq_verify.log")
}

# Memory and performance
MEMORY_CONFIG = {
    "max_batch_size": 100,
    "cache_size": 1000,
    "update_decay_days": 30,  # Decay old information after 30 days
    "min_cluster_size": 2,
    "max_cluster_size": 100
}

# Sample data paths
SAMPLE_DATA = {
    "historical_disasters": DATA_DIR / "historical_disasters.json",
    "sample_reports": DATA_DIR / "sample_reports"
}