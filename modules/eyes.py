"""
Transformation des yeux masculins vers un aspect féminin
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List
from .utils import warp_affine, create_mask_from_polygon, smooth_mask

def feminize_eyes(image: np.ndarray, landmarks: Dict, 
                  intensity: float = 0.7) -> np.ndarray:
    """
    Transforme les yeux pour un aspect plus féminin
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        intensity: Intensité de la transformation (0.0 à 1.0)
        
    Returns:
        Image avec yeux transformés
    """
    if image is None or image.size == 0:
        return image
    
    result = image.copy()
    
    # Validation des landmarks
    if 'left_eye' not in landmarks and 'right_eye' not in landmarks:
        print("Avertissement: Aucun landmark d'œil détecté")
        return result
    
    # Transformation pour chaque œil
    eye_transformed = False
    
    if 'left_eye' in landmarks and len(landmarks['left_eye']) >= 6:
        try:
            result = _transform_eye(result, landmarks['left_eye'], 'left', intensity)
            eye_transformed = True
        except Exception as e:
            print(f"Erreur transformation œil gauche: {e}")
    
    if 'right_eye' in landmarks and len(landmarks['right_eye']) >= 6:
        try:
            result = _transform_eye(result, landmarks['right_eye'], 'right', intensity)
            eye_transformed = True
        except Exception as e:
            print(f"Erreur transformation œil droit: {e}")
    
    # Transformation des sourcils (optionnel)
    if eye_transformed:
        result = _transform_eyebrows(result, landmarks, intensity * 0.5)
    
    return result

def _transform_eye(image: np.ndarray, eye_points: List[Tuple[int, int]], 
                   side: str, intensity: float) -> np.ndarray:
    """
    Transforme un œil individuel
    """
    # Convertir en numpy array
    points = np.array(eye_points, dtype=np.float32)
    
    if len(points) < 6:
        return image
    
    # Calculer le centre et la taille moyenne
    center = np.mean(points, axis=0)
    
    # Facteur d'agrandissement (plus grand = plus féminin)
    scale = 1.0 + (intensity * 0.15)  # 0-15% d'agrandissement
    
    # Créer des points agrandis
    new_points = center + (points - center) * scale
    
    # Créer un masque pour l'œil
    mask = create_mask_from_polygon(image.shape[:2], eye_points)
    
    # Obtenir les points pour la triangulation
    src_tri = _get_eye_triangulation(points)
    dst_tri = _get_eye_triangulation(new_points)
    
    # Appliquer la transformation affine
    warped = warp_affine(image, src_tri, dst_tri, image.shape[:2])
    
    # Créer un masque adouci pour un blending naturel
    mask_blur = smooth_mask(mask, kernel_size=15)
    mask_normalized = mask_blur.astype(np.float32) / 255.0
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    
    # Mélanger l'image transformée avec l'original
    result = (warped * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    # Éclaircir légèrement la région de l'œil
    result = _brighten_eye_region(result, eye_points, intensity * 0.3)
    
    # Adoucir les bords
    result = _soften_eye_edges(result, eye_points, intensity * 0.2)
    
    return result

def _get_eye_triangulation(points: np.ndarray) -> np.ndarray:
    """
    Sélectionne 3 points stratégiques pour la transformation affine d'un œil
    """
    if len(points) < 6:
        return points[:3]
    
    # Pour un œil, on prend:
    # 1. Le point le plus à gauche (coin externe)
    # 2. Le point le plus à droite (coin interne)
    # 3. Le point du milieu en bas
    
    left_idx = points[:, 0].argmin()
    right_idx = points[:, 0].argmax()
    
    # Chercher un point du bas (pas trop à gauche ni à droite)
    bottom_candidates = []
    for i, (x, y) in enumerate(points):
        if y > np.mean(points[:, 1]):  # Points du bas
            # Éviter les points trop latéraux
            if abs(x - points[left_idx][0]) > 5 and abs(x - points[right_idx][0]) > 5:
                bottom_candidates.append((i, y))
    
    if bottom_candidates:
        bottom_idx = max(bottom_candidates, key=lambda x: x[1])[0]
    else:
        bottom_idx = points[:, 1].argmax()
    
    return np.array([
        points[left_idx],
        points[right_idx],
        points[bottom_idx]
    ], dtype=np.float32)

def _brighten_eye_region(image: np.ndarray, eye_points: List[Tuple[int, int]], 
                        intensity: float) -> np.ndarray:
    """
    Éclaircit légèrement la région de l'œil
    """
    result = image.copy()
    
    # Créer un masque pour l'œil
    mask = create_mask_from_polygon(image.shape[:2], eye_points)
    
    # Convertir en HSV pour ajuster la valeur (brightness)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # Augmenter la valeur dans la région de l'œil
    mask_normalized = mask.astype(np.float32) / 255.0
    brightness_boost = 20 * intensity  # Jusqu'à +20 en valeur
    
    v_float = v.astype(np.float32)
    v_float += mask_normalized * brightness_boost
    v_float = np.clip(v_float, 0, 255)
    v = v_float.astype(np.uint8)
    
    # Reconvertir en BGR
    hsv_bright = cv2.merge([h, s, v])
    bright_eye = cv2.cvtColor(hsv_bright, cv2.COLOR_HSV2BGR)
    
    # Mélanger avec l'original
    mask_blur = smooth_mask(mask, kernel_size=11)
    mask_normalized = mask_blur.astype(np.float32) / 255.0
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    
    result = (bright_eye * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _soften_eye_edges(image: np.ndarray, eye_points: List[Tuple[int, int]], 
                     intensity: float) -> np.ndarray:
    """
    Adoucit les bords de la région des yeux
    """
    if intensity <= 0.1:
        return image
    
    result = image.copy()
    
    # Créer un masque légèrement dilaté pour inclure les bords
    mask = create_mask_from_polygon(image.shape[:2], eye_points)
    
    # Dilater le masque
    kernel = np.ones((3, 3), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)
    
    # Appliquer un flou léger uniquement sur les bords
    edge_mask = cv2.subtract(dilated_mask, mask)
    edge_mask_blur = smooth_mask(edge_mask, kernel_size=5)
    
    # Appliquer un flou gaussien à l'image
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    
    # Mélanger seulement sur les bords
    mask_normalized = edge_mask_blur.astype(np.float32) / 255.0 * intensity
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    
    result = (blurred * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _transform_eyebrows(image: np.ndarray, landmarks: Dict, 
                       intensity: float) -> np.ndarray:
    """
    Transforme les sourcils pour un aspect plus féminin
    """
    result = image.copy()
    
    # Sourcil gauche
    if 'left_eyebrow' in landmarks and len(landmarks['left_eyebrow']) >= 3:
        result = _soften_eyebrow(result, landmarks['left_eyebrow'], intensity)
    
    # Sourcil droit
    if 'right_eyebrow' in landmarks and len(landmarks['right_eyebrow']) >= 3:
        result = _soften_eyebrow(result, landmarks['right_eyebrow'], intensity)
    
    return result

def _soften_eyebrow(image: np.ndarray, brow_points: List[Tuple[int, int]], 
                   intensity: float) -> np.ndarray:
    """
    Adoucit et affine un sourcil
    """
    result = image.copy()
    
    # Créer un masque pour le sourcil
    mask = create_mask_from_polygon(image.shape[:2], brow_points)
    
    # Réduire légèrement la taille du masque (érosion)
    if intensity > 0.3:
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
    
    # Adoucir les bords du masque
    mask_blur = smooth_mask(mask, kernel_size=7)
    mask_normalized = mask_blur.astype(np.float32) / 255.0
    
    # Assombrir légèrement le sourcil (plus subtil)
    darkened = cv2.multiply(image, np.array([0.95, 0.95, 0.95], dtype=np.float32))
    
    # Mélanger
    mask_3d = np.stack([mask_normalized] * 3, axis=2) * intensity
    result = (darkened * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    return result

def enlarge_eyes(image: np.ndarray, landmarks: Dict, 
                 scale_factor: float = 1.1) -> np.ndarray:
    """
    Agrandit les yeux (fonction alternative simplifiée)
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        scale_factor: Facteur d'agrandissement (1.0 = pas de changement)
        
    Returns:
        Image avec yeux agrandis
    """
    if scale_factor <= 1.0:
        return image
    
    result = image.copy()
    
    for eye_key in ['left_eye', 'right_eye']:
        if eye_key in landmarks:
            points = landmarks[eye_key]
            if len(points) < 6:
                continue
            
            center = np.mean(points, axis=0)
            
            # Créer des points agrandis
            new_points = []
            for (x, y) in points:
                dx = x - center[0]
                dy = y - center[1]
                new_x = center[0] + dx * scale_factor
                new_y = center[1] + dy * scale_factor
                new_points.append((new_x, new_y))
            
            # Appliquer la transformation
            mask = create_mask_from_polygon(image.shape[:2], points)
            
            if len(points) >= 3 and len(new_points) >= 3:
                src_tri = np.array(points[:3], dtype=np.float32)
                dst_tri = np.array(new_points[:3], dtype=np.float32)
                
                warped = warp_affine(image, src_tri, dst_tri, image.shape[:2])
                
                # Mélanger avec masque adouci
                mask_blur = smooth_mask(mask, kernel_size=11)
                mask_normalized = mask_blur.astype(np.float32) / 255.0
                mask_3d = np.stack([mask_normalized] * 3, axis=2)
                
                result = (warped * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result