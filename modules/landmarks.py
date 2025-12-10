"""
Détection des landmarks faciaux avec MediaPipe
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple, Optional

class FacialLandmarkDetector:
    """Détecteur de landmarks faciaux avec MediaPipe"""
    
    def __init__(self, static_image_mode: bool = True, max_num_faces: int = 1):
        """
        Initialise le détecteur MediaPipe
        
        Args:
            static_image_mode: Mode image statique
            max_num_faces: Nombre max de visages à détecter
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.3,  # Plus permissif
            min_tracking_confidence=0.3
        )
        
        # Indices CORRECTS pour MediaPipe Face Mesh (468 points)
        # Basés sur la documentation officielle MediaPipe
        self.LANDMARK_INDICES = {
            # Contour du visage (points sélectionnés)
            'face_contour': [
                10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
                361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
                176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
                162, 21, 54, 103, 67, 109
            ],
            
            # Sourcils gauche
            'left_eyebrow': [70, 63, 105, 66, 107],
            
            # Sourcils droit
            'right_eyebrow': [300, 293, 334, 296, 336],
            
            # Œil gauche (points du contour)
            'left_eye': [
                33, 133, 157, 158, 159, 160, 161, 246, 
                173, 155, 154, 153, 145, 144, 163, 7
            ],
            
            # Œil droit (points du contour)
            'right_eye': [
                362, 263, 386, 387, 388, 466, 390, 
                373, 374, 380, 381, 382, 384, 385, 359, 253
            ],
            
            # Lèvres externes
            'lips_outer': [
                61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
                291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95
            ],
            
            # Lèvres internes
            'lips_inner': [
                78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
                308, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146
            ],
            
            # Nez
            'nose': [
                1, 2, 98, 327, 326, 2, 97, 326, 327, 278,
                279, 420, 360, 363, 281, 5, 51, 45, 275, 4
            ],
            
            # Joues (points approximatifs)
            'cheeks': [117, 346, 347, 348, 116, 123, 147, 213, 215, 345]
        }
    
    def detect(self, image: np.ndarray) -> Optional[Dict]:
        """
        Détecte les landmarks sur une image
        
        Args:
            image: Image en BGR
            
        Returns:
            Dictionnaire de landmarks normalisés ou None si échec
        """
        if image is None or image.size == 0:
            print("Erreur: Image vide")
            return None
        
        # Convertir en RGB (MediaPipe utilise RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # Détection
        results = self.face_mesh.process(image_rgb)
        
        if not results.multi_face_landmarks:
            print("Avertissement: Aucun visage détecté")
            return None
        
        # Prendre le premier visage (le plus grand/central)
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extraire les landmarks pour chaque région
        landmarks = {}
        for region_name, indices in self.LANDMARK_INDICES.items():
            points = []
            for idx in indices:
                if idx < len(face_landmarks.landmark):
                    landmark = face_landmarks.landmark[idx]
                    # Convertir en coordonnées pixels
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    # S'assurer que les points sont dans l'image
                    x = max(0, min(x, w - 1))
                    y = max(0, min(y, h - 1))
                    points.append((x, y))
            
            if points:  # Ne garder que les régions avec des points
                landmarks[region_name] = points
        
        # Ajouter des régions calculées
        landmarks = self._add_calculated_regions(landmarks, h, w)
        
        # Valider les landmarks
        if not self._validate_landmarks(landmarks, (h, w)):
            print("Avertissement: Landmarks potentiellement invalides")
        
        return landmarks
    
    def _add_calculated_regions(self, landmarks: Dict, h: int, w: int) -> Dict:
        """Ajoute des régions calculées à partir des landmarks existants"""
        if 'left_eyebrow' in landmarks and 'right_eyebrow' in landmarks:
            # Front (estimé au-dessus des sourcils)
            left_brow = landmarks['left_eyebrow'][0]
            right_brow = landmarks['right_eyebrow'][-1]
            
            landmarks['forehead'] = [
                (left_brow[0] - 20, max(0, left_brow[1] - 50)),
                ((left_brow[0] + right_brow[0]) // 2, max(0, left_brow[1] - 60)),
                (right_brow[0] + 20, max(0, right_brow[1] - 50))
            ]
        
        # Mâchoire (simplifiée)
        if 'face_contour' in landmarks:
            landmarks['jawline'] = landmarks['face_contour'][:17]
        
        return landmarks
    
    def _validate_landmarks(self, landmarks: Dict, image_shape: Tuple[int, int]) -> bool:
        """Valide la qualité des landmarks"""
        h, w = image_shape[:2]
        
        # Vérifications basiques
        if not landmarks:
            return False
        
        # Vérifier que nous avons les régions essentielles
        essential_regions = ['left_eye', 'right_eye', 'face_contour']
        for region in essential_regions:
            if region not in landmarks or len(landmarks[region]) < 3:
                print(f"Avertissement: Région essentielle manquante: {region}")
                return False
        
        # Vérifier les proportions
        if 'left_eye' in landmarks and 'right_eye' in landmarks:
            left_center = np.mean(landmarks['left_eye'], axis=0)
            right_center = np.mean(landmarks['right_eye'], axis=0)
            eye_distance = np.linalg.norm(left_center - right_center)
            
            # La distance entre les yeux devrait être raisonnable
            min_distance = w * 0.1  # Au moins 10% de la largeur
            max_distance = w * 0.5  # Pas plus de 50% de la largeur
            
            if eye_distance < min_distance or eye_distance > max_distance:
                print(f"Avertissement: Distance anormale entre yeux: {eye_distance:.1f}px")
                return False
        
        return True
    
    def visualize(self, image: np.ndarray, landmarks: Dict, 
                  connections: bool = True, points: bool = True) -> np.ndarray:
        """
        Visualise les landmarks sur l'image
        
        Args:
            image: Image originale
            landmarks: Dictionnaire de landmarks
            connections: Dessiner les connections
            points: Dessiner les points
            
        Returns:
            Image avec landmarks visualisés
        """
        vis = image.copy()
        
        # Couleurs pour différentes régions
        colors = {
            'face_contour': (0, 255, 0),      # Vert
            'left_eye': (255, 0, 0),          # Bleu
            'right_eye': (255, 0, 0),         # Bleu
            'left_eyebrow': (0, 255, 255),    # Jaune
            'right_eyebrow': (0, 255, 255),   # Jaune
            'lips_outer': (0, 0, 255),        # Rouge
            'lips_inner': (255, 0, 255),      # Magenta
            'nose': (255, 255, 0),            # Cyan
            'forehead': (255, 165, 0),        # Orange
            'cheeks': (255, 192, 203),        # Rose
        }
        
        # Dessiner les points et connections
        for region_name, region_points in landmarks.items():
            if region_name not in colors or not region_points:
                continue
            
            color = colors[region_name]
            pts_array = np.array(region_points, dtype=np.int32)
            
            # Dessiner les points
            if points:
                for (x, y) in region_points:
                    cv2.circle(vis, (x, y), 3, color, -1)
                    cv2.circle(vis, (x, y), 4, (255, 255, 255), 1)
            
            # Dessiner les connections (contours)
            if connections and len(region_points) > 2:
                if region_name in ['face_contour', 'lips_outer', 'lips_inner']:
                    cv2.polylines(vis, [pts_array], True, color, 2)
                elif region_name in ['left_eye', 'right_eye']:
                    cv2.polylines(vis, [pts_array], True, color, 2)
                elif region_name in ['left_eyebrow', 'right_eyebrow', 'forehead']:
                    cv2.polylines(vis, [pts_array], False, color, 2)
        
        # Ajouter une légende
        legend_y = 30
        for region_name, color in colors.items():
            if region_name in landmarks:
                cv2.putText(vis, region_name, (10, legend_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                legend_y += 20
        
        return vis

# Fonction d'interface simplifiée
def detect_landmarks(image: np.ndarray, visualize: bool = False) -> Dict:
    """
    Fonction principale de détection des landmarks
    
    Args:
        image: Image en BGR
        visualize: Retourner l'image avec landmarks visualisés
        
    Returns:
        Dictionnaire de landmarks ou tuple (landmarks, visualization) si visualize=True
    """
    detector = FacialLandmarkDetector()
    landmarks = detector.detect(image)
    
    if landmarks is None:
        raise ValueError("Aucun visage détecté dans l'image. Essayez avec une photo frontale bien éclairée.")
    
    if visualize:
        visualization = detector.visualize(image, landmarks)
        return landmarks, visualization
    
    return landmarks