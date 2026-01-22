"""
ResQ-Verify Privacy Protection
Handles face blurring and PII anonymization
"""

import cv2
import numpy as np
from PIL import Image
import spacy
from typing import Union, List, Tuple
import re

from src.config import PRIVACY_CONFIG


class PrivacyProtector:
    """Handles privacy protection for disaster reports"""
    
    def __init__(self):
        """Initialize privacy protection tools"""
        
        # Load spaCy for NER
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            print("⚠️  Warning: spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Load Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.config = PRIVACY_CONFIG
        
    def blur_faces(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_pil: bool = True
    ) -> Union[np.ndarray, Image.Image]:
        """
        Detect and blur faces in an image
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            return_pil: If True, return PIL Image, else numpy array
            
        Returns:
            Image with blurred faces
        """
        if not self.config["blur_faces"]:
            return image
        
        # Convert to numpy array
        if isinstance(image, str):
            img_array = cv2.imread(image)
        elif isinstance(image, Image.Image):
            img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            img_array = image.copy()
        
        # Convert to grayscale for detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Blur each face
        for (x, y, w, h) in faces:
            # Extract face region
            face_region = img_array[y:y+h, x:x+w]
            
            # Apply Gaussian blur
            blurred_face = cv2.GaussianBlur(
                face_region,
                self.config["blur_kernel_size"],
                0
            )
            
            # Replace face with blurred version
            img_array[y:y+h, x:x+w] = blurred_face
        
        # Convert back to PIL if requested
        if return_pil:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
            return Image.fromarray(img_array)
        
        return img_array
    
    def anonymize_text(self, text: str) -> Tuple[str, List[dict]]:
        """
        Anonymize PII in text using NER
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (anonymized_text, list of redacted entities)
        """
        if not self.config["anonymize_pii"] or self.nlp is None:
            return text, []
        
        # Process text with spaCy
        doc = self.nlp(text)
        
        # Track redacted entities
        redacted = []
        anonymized_text = text
        
        # Sort entities by position (reverse order to avoid offset issues)
        entities = sorted(doc.ents, key=lambda e: e.start_char, reverse=True)
        
        for ent in entities:
            if ent.label_ in self.config["pii_types"]:
                # Replace entity with redaction token
                anonymized_text = (
                    anonymized_text[:ent.start_char] +
                    self.config["replacement_token"] +
                    anonymized_text[ent.end_char:]
                )
                
                redacted.append({
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char
                })
        
        # Also anonymize phone numbers and emails with regex
        anonymized_text, phone_redacted = self._anonymize_phone_numbers(anonymized_text)
        anonymized_text, email_redacted = self._anonymize_emails(anonymized_text)
        
        redacted.extend(phone_redacted)
        redacted.extend(email_redacted)
        
        return anonymized_text, redacted
    
    def _anonymize_phone_numbers(self, text: str) -> Tuple[str, List[dict]]:
        """Anonymize phone numbers using regex"""
        
        phone_pattern = r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
        redacted = []
        
        for match in re.finditer(phone_pattern, text):
            redacted.append({
                "text": match.group(),
                "label": "PHONE",
                "start": match.start(),
                "end": match.end()
            })
        
        text = re.sub(phone_pattern, self.config["replacement_token"], text)
        
        return text, redacted
    
    def _anonymize_emails(self, text: str) -> Tuple[str, List[dict]]:
        """Anonymize email addresses using regex"""
        
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        redacted = []
        
        for match in re.finditer(email_pattern, text):
            redacted.append({
                "text": match.group(),
                "label": "EMAIL",
                "start": match.start(),
                "end": match.end()
            })
        
        text = re.sub(email_pattern, self.config["replacement_token"], text)
        
        return text, redacted
    
    def process_report(
        self,
        text: str,
        image: Union[str, np.ndarray, Image.Image, None] = None
    ) -> dict:
        """
        Process a complete report for privacy protection
        
        Args:
            text: Report text
            image: Optional report image
            
        Returns:
            Dictionary with anonymized content and metadata
        """
        # Anonymize text
        anonymized_text, text_redactions = self.anonymize_text(text)
        
        result = {
            "original_text": text,
            "anonymized_text": anonymized_text,
            "text_redactions": text_redactions,
            "faces_blurred": 0
        }
        
        # Process image if provided
        if image is not None:
            # Convert to numpy for face detection
            if isinstance(image, str):
                img_array = cv2.imread(image)
            elif isinstance(image, Image.Image):
                img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            else:
                img_array = image
            
            # Detect faces before blurring to count them
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            result["faces_blurred"] = len(faces)
            result["anonymized_image"] = self.blur_faces(image, return_pil=True)
        
        return result
    
    def get_privacy_summary(self, report_result: dict) -> str:
        """
        Generate a human-readable privacy protection summary
        
        Args:
            report_result: Result from process_report()
            
        Returns:
            Summary string
        """
        summary_parts = []
        
        if report_result["text_redactions"]:
            redaction_counts = {}
            for redaction in report_result["text_redactions"]:
                label = redaction["label"]
                redaction_counts[label] = redaction_counts.get(label, 0) + 1
            
            redaction_str = ", ".join([
                f"{count} {label.lower()}(s)"
                for label, count in redaction_counts.items()
            ])
            summary_parts.append(f"Redacted: {redaction_str}")
        
        if report_result["faces_blurred"] > 0:
            summary_parts.append(
                f"Blurred {report_result['faces_blurred']} face(s)"
            )
        
        if not summary_parts:
            return "No privacy-sensitive content detected"
        
        return " | ".join(summary_parts)


def demonstrate_privacy_protection():
    """Demonstration of privacy protection features"""
    
    protector = PrivacyProtector()
    
    # Example text with PII
    sample_text = """
    Emergency report from John Smith at 555-123-4567.
    Contact email: john.smith@example.com
    Location: 123 Main Street, Springfield
    We need immediate assistance for injured people.
    """
    
    print("Original text:")
    print(sample_text)
    print("\n" + "="*60 + "\n")
    
    anonymized_text, redactions = protector.anonymize_text(sample_text)
    
    print("Anonymized text:")
    print(anonymized_text)
    print("\nRedactions:", redactions)
    
    return protector


if __name__ == "__main__":
    demonstrate_privacy_protection()