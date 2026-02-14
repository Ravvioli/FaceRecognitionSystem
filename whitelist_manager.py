"""Whitelist management - load reference faces and match against them."""

import os
from pathlib import Path
import numpy as np
import cv2
from deepface import DeepFace
import config


class WhitelistManager:
    """Manages whitelist of approved faces."""
    
    def __init__(self, face_recognizer):
        """
        Initialize whitelist manager.
        
        Args:
            face_recognizer: FaceRecognizer instance for embedding extraction
        """
        self.face_recognizer = face_recognizer
        self.whitelist = {}  # {name: embedding}
        self._load_whitelist()
    
    def _load_whitelist(self):
        """Load all face images from whitelist folder."""
        whitelist_path = Path(config.WHITELIST_FOLDER)
        
        if not whitelist_path.exists():
            print(f"Creating whitelist folder: {whitelist_path}")
            whitelist_path.mkdir(parents=True)
            return
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for img_path in whitelist_path.iterdir():
            if img_path.suffix.lower() not in image_extensions:
                continue
            
            # Use filename (without extension) as person's name
            name = img_path.stem
            
            try:
                # Get embedding using DeepFace
                result = DeepFace.represent(
                    img_path=str(img_path),
                    model_name=config.MODEL_NAME,
                    detector_backend=config.DETECTOR_BACKEND,
                    enforce_detection=True
                )
                
                if result:
                    self.whitelist[name] = np.array(result[0]['embedding'])
                    print(f"Loaded: {name}")
                    
            except Exception as e:
                print(f"Warning: Could not process {img_path}: {e}")
        
        print(f"Whitelist loaded: {len(self.whitelist)} people")
    
    def check_face(self, embedding: np.ndarray) -> tuple:
        """
        Check if face embedding matches anyone in whitelist.
        
        Args:
            embedding: Face embedding vector
            
        Returns:
            (is_approved, name, distance)
        """
        if not self.whitelist:
            return False, "NO_WHITELIST", 1.0
        
        best_match = None
        best_distance = float('inf')
        
        for name, ref_embedding in self.whitelist.items():
            # Cosine distance
            similarity = np.dot(embedding, ref_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(ref_embedding)
            )
            distance = 1 - similarity
            
            if distance < best_distance:
                best_distance = distance
                best_match = name
        
        is_approved = best_distance <= config.DISTANCE_THRESHOLD
        
        return is_approved, best_match, best_distance
