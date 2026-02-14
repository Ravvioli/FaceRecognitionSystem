"""Face detection and embedding extraction using DeepFace."""

import numpy as np
from deepface import DeepFace
import config


class FaceRecognizer:
    """Handles face detection and embedding extraction."""
    
    def __init__(self):
        """Initialize DeepFace model."""
        print(f"Loading model: {config.MODEL_NAME}...")
        # Pre-load the model by running a dummy operation
        try:
            # This will download and cache the model
            DeepFace.build_model(config.MODEL_NAME)
        except Exception:
            pass  # Model will be loaded on first use
        print("Model ready!")
    
    def detect_faces(self, frame: np.ndarray) -> list:
        """
        Detect faces in frame and extract embeddings.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            List of dicts with 'bbox', 'embedding'
        """
        try:
            # Extract embeddings for all faces in frame
            results = DeepFace.represent(
                img_path=frame,
                model_name=config.MODEL_NAME,
                detector_backend=config.DETECTOR_BACKEND,
                enforce_detection=False
            )
        except Exception:
            return []
        
        faces = []
        for result in results:
            # Get facial area
            area = result.get('facial_area', {})
            if not area:
                continue
                
            x = area.get('x', 0)
            y = area.get('y', 0)
            w = area.get('w', 0)
            h = area.get('h', 0)
            
            faces.append({
                'bbox': [x, y, x + w, y + h],
                'embedding': np.array(result['embedding'])
            })
        
        return faces
