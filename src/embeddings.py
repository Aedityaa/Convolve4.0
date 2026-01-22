"""
ResQ-Verify Embedding Models
Handles text and image embeddings using Sentence Transformers and CLIP
"""

import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from typing import Union, List
import io

from src.config import EMBEDDING_MODELS, VECTOR_DIMS


class EmbeddingManager:
    """Manages text and image embedding generation"""
    
    def __init__(self, device: str = None):
        """
        Initialize embedding models
        
        Args:
            device: 'cuda', 'mps', or 'cpu'. Auto-detects if None.
        """
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"🔧 Initializing embedding models on {self.device}...")
        
        # Text embedding model (Sentence-BERT)
        self.text_model = SentenceTransformer(
            EMBEDDING_MODELS["text"],
            device=self.device
        )
        
        # Image embedding model (CLIP)
        self.clip_model = CLIPModel.from_pretrained(
            EMBEDDING_MODELS["clip"]
        ).to(self.device)
        
        self.clip_processor = CLIPProcessor.from_pretrained(
            EMBEDDING_MODELS["clip"]
        )
        
        print("✅ Embedding models loaded successfully")
        
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate text embeddings
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            numpy array of shape (n, 384) for single text or batch
        """
        if isinstance(text, str):
            text = [text]
        
        embeddings = self.text_model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        return embeddings
    
    def encode_image(self, image: Union[str, Image.Image, bytes]) -> np.ndarray:
        """
        Generate image embeddings using CLIP
        
        Args:
            image: Path to image file, PIL Image, or bytes
            
        Returns:
            numpy array of shape (512,)
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        
        # Process image with CLIP
        inputs = self.clip_processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate embedding
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        
        # Normalize and convert to numpy
        embedding = image_features / image_features.norm(dim=-1, keepdim=True)
        embedding = embedding.cpu().numpy().squeeze()
        
        return embedding
    
    def encode_image_batch(self, images: List[Union[str, Image.Image]]) -> np.ndarray:
        """
        Generate embeddings for multiple images
        
        Args:
            images: List of image paths or PIL Images
            
        Returns:
            numpy array of shape (n, 512)
        """
        # Load all images
        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)
        
        # Process batch
        inputs = self.clip_processor(
            images=pil_images,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate embeddings
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        
        # Normalize
        embeddings = image_features / image_features.norm(dim=-1, keepdim=True)
        embeddings = embeddings.cpu().numpy()
        
        return embeddings
    
    def encode_multimodal(
        self,
        text: str,
        image: Union[str, Image.Image, bytes, None] = None
    ) -> dict:
        """
        Generate both text and image embeddings
        
        Args:
            text: Text description
            image: Optional image
            
        Returns:
            Dictionary with 'text' and optionally 'image' embeddings
        """
        embeddings = {
            "text": self.encode_text(text)[0]
        }
        
        if image is not None:
            embeddings["image"] = self.encode_image(image)
        
        return embeddings
    
    def combine_embeddings(
        self,
        text_embedding: np.ndarray,
        image_embedding: np.ndarray,
        text_weight: float = 0.6,
        image_weight: float = 0.4
    ) -> np.ndarray:
        """
        Combine text and image embeddings with optional weighting
        
        Args:
            text_embedding: Text vector (384,)
            image_embedding: Image vector (512,)
            text_weight: Weight for text embedding
            image_weight: Weight for image embedding
            
        Returns:
            Combined vector (896,)
        """
        # Normalize weights
        total_weight = text_weight + image_weight
        text_weight /= total_weight
        image_weight /= total_weight
        
        # Weight embeddings
        weighted_text = text_embedding * text_weight
        weighted_image = image_embedding * image_weight
        
        # Concatenate
        combined = np.concatenate([weighted_text, weighted_image])
        
        # L2 normalize
        combined = combined / np.linalg.norm(combined)
        
        return combined
    
    def semantic_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score between 0 and 1
        """
        # Cosine similarity
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
        
        return float(similarity)
    
    def extract_geographic_features(self, location: dict) -> np.ndarray:
        """
        Convert geographic coordinates to feature vector
        
        Args:
            location: {"lat": float, "lon": float}
            
        Returns:
            Geographic feature vector
        """
        lat = location.get("lat", 0.0)
        lon = location.get("lon", 0.0)
        
        # Simple encoding using sin/cos for cyclical nature of coordinates
        features = np.array([
            np.sin(np.radians(lat)),
            np.cos(np.radians(lat)),
            np.sin(np.radians(lon)),
            np.cos(np.radians(lon))
        ])
        
        return features


class MetadataExtractor:
    """Extracts structured metadata from disaster reports"""
    
    @staticmethod
    def extract_disaster_type(text: str) -> str:
        """
        Extract disaster type from text using keyword matching
        
        Args:
            text: Report text
            
        Returns:
            Disaster type string
        """
        text_lower = text.lower()
        
        disaster_keywords = {
            "earthquake": ["earthquake", "tremor", "seismic", "quake"],
            "flood": ["flood", "flooding", "inundation", "overflow"],
            "hurricane": ["hurricane", "cyclone", "typhoon"],
            "wildfire": ["wildfire", "forest fire", "bushfire"],
            "tornado": ["tornado", "twister"],
            "tsunami": ["tsunami", "tidal wave"],
            "landslide": ["landslide", "mudslide", "rockslide"],
            "explosion": ["explosion", "blast", "detonation"],
            "building_collapse": ["collapse", "building collapse", "structural failure"]
        }
        
        for disaster_type, keywords in disaster_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return disaster_type
        
        return "other"
    
    @staticmethod
    def extract_severity_indicators(text: str) -> dict:
        """
        Extract severity indicators from text
        
        Args:
            text: Report text
            
        Returns:
            Dictionary of severity indicators
        """
        text_lower = text.lower()
        
        severity = {
            "casualties_mentioned": any(word in text_lower for word in [
                "death", "died", "killed", "casualty", "casualties", "fatality"
            ]),
            "injuries_mentioned": any(word in text_lower for word in [
                "injured", "hurt", "wounded", "victim"
            ]),
            "urgent": any(word in text_lower for word in [
                "urgent", "emergency", "critical", "help", "sos", "immediate"
            ]),
            "large_scale": any(word in text_lower for word in [
                "widespread", "massive", "large scale", "extensive", "major"
            ])
        }
        
        return severity