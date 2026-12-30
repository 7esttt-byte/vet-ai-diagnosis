"""
X-ray Analysis Module
"""

import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XRayAnalyzer:
    """
    Analyze veterinary X-ray images using deep learning
    """

    def __init__(self, model_path: Optional[str] = None):
        """Initialize X-ray analyzer"""
        self.model = None
        self.class_names = [
            'Normal',
            'Pneumonia',
            'Fracture',
            'Arthritis',
            'Tumor',
            'Foreign Body'
        ]

        if model_path:
            self.load_model(model_path)
        else:
            self._build_default_model()

    def _build_default_model(self):
        """Build default CNN model"""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(len(self.class_names), activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        logger.info("Default model built successfully")

    def load_model(self, model_path: str):
        """Load pre-trained model"""
        self.model = tf.keras.models.load_model(model_path)
        logger.info(f"Model loaded from {model_path}")

    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess X-ray image

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed image array
        """
        # Load image
        img = Image.open(image_path)

        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Resize to model input size
        img = img.resize((224, 224))

        # Convert to array and normalize
        img_array = np.array(img) / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def predict(self, image_path: str) -> Dict:
        """
        Predict diagnosis from X-ray image

        Args:
            image_path: Path to X-ray image

        Returns:
            Dictionary with diagnosis, confidence, and recommendations
        """
        # Preprocess
        img_array = self.preprocess_image(image_path)

        # Predict
        predictions = self.model.predict(img_array)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])

        diagnosis = self.class_names[predicted_class]

        # Get recommendations
        recommendations = self._get_recommendations(diagnosis, confidence)

        result = {
            'diagnosis': diagnosis,
            'confidence': confidence,
            'all_probabilities': {
                self.class_names[i]: float(predictions[0][i])
                for i in range(len(self.class_names))
            },
            'recommendations': recommendations,
            'image_path': image_path
        }

        logger.info(f"Prediction: {diagnosis} (confidence: {confidence:.2%})")

        return result

    def _get_recommendations(self, diagnosis: str, confidence: float) -> List[str]:
        """Get treatment recommendations based on diagnosis"""
        recommendations = {
            'Normal': [
                'Continue regular checkups',
                'Maintain healthy diet',
                'Regular exercise'
            ],
            'Pneumonia': [
                'Immediate antibiotic treatment',
                'Rest and isolation',
                'Monitor breathing',
                'Follow-up X-ray in 1 week'
            ],
            'Fracture': [
                'Immediate immobilization',
                'Pain management',
                'Surgical consultation',
                'Restricted activity for 6-8 weeks'
            ],
            'Arthritis': [
                'Anti-inflammatory medication',
                'Weight management',
                'Physical therapy',
                'Joint supplements'
            ],
            'Tumor': [
                'Immediate biopsy required',
                'Oncology consultation',
                'Staging tests',
                'Discuss treatment options'
            ],
            'Foreign Body': [
                'Emergency surgery likely',
                'Do not feed or give water',
                'Immediate veterinary attention',
                'Monitor for obstruction signs'
            ]
        }

        base_recs = recommendations.get(diagnosis, ['Consult veterinarian'])

        # Add confidence-based recommendations
        if confidence < 0.7:
            base_recs.insert(0, 'Low confidence - recommend second opinion')

        return base_recs

    def batch_predict(self, image_paths: List[str]) -> List[Dict]:
        """
        Predict multiple images

        Args:
            image_paths: List of image paths

        Returns:
            List of prediction results
        """
        results = []
        for path in image_paths:
            try:
                result = self.predict(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {path}: {str(e)}")
                results.append({
                    'error': str(e),
                    'image_path': path
                })

        return results
