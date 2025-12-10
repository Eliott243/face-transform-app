"""
Fusion harmonieuse des transformations
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple
from .utils import alpha_blend, seamless_blend, adjust_brightness_contrast, smooth_mask

def merge_transformations(original: np.ndarray, 
                         transformed_images: List[np.ndarray],
                         landmarks: Dict) -> np.ndarray:
    """
    Fusionne toutes les transformations en une image cohérente
    
    Args:
        original: Image originale
        transformed_images: Liste des images transformées (dans l'ordre d'application)
        landmarks: Dictionnaire de landmarks
        
    Returns:
        Image finale fusionnée
    """
    if not transformed_images:
        return original
    
    if len(transformed_images) == 1:
        # Si une seule transformation, harmoniser avec l'original
        return _harmonize_single_transformation(original, transformed_images[0], landmarks)
    
    # Pour plusieurs transformations, fusionner progressivement
    result = original.copy()
    
    # Poids progressifs (les transformations tardives ont plus de poids)
    total_steps = len(transformed_images)
    
    for i, transformed in enumerate(transformed_images):
        # Calculer le poids basé sur la position dans le pipeline
        # Les transformations tardives (yeux, lèvres) ont plus d'impact
        weight = (i + 1) / total_steps * 0.5  # 0-50% de poids
        
        # Fusion alpha avec poids progressif
        result = alpha_blend(result, transformed, weight)
    
    # Ajustements finaux d'harmonisation
    result = _final_harmonization(result, original, landmarks)
    
    return result

def _harmonize_single_transformation(original: np.ndarray, transformed: np.ndarray,
                                    landmarks: Dict) -> np.ndarray:
    """
    Harmonise une seule transformation avec l'original
    """
    # Identifier la région transformée en comparant avec l'original
    diff = cv2.absdiff(original, transformed)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    
    # Seuiller pour obtenir un masque des zones modifiées
    _, mask = cv2.threshold(diff_gray, 10, 255, cv2.THRESH_BINARY)
    
    if mask.sum() == 0:
        return transformed
    
    # Adoucir le masque
    mask_blur = smooth_mask(mask, kernel_size=21)
    mask_normalized = mask_blur.astype(np.float32) / 255.0
    
    # Fusionner avec correction colorimétrique
    corrected = _color_match(transformed, original)
    
    # Mélanger progressivement
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    result = (corrected * mask_3d + original * (1 - mask_3d)).astype(np.uint8)
    
    # Ajustements finaux
    result = _apply_final_touches(result, original)
    
    return result

def _final_harmonization(current: np.ndarray, original: np.ndarray, 
                        landmarks: Dict) -> np.ndarray:
    """
    Applique les ajustements finaux d'harmonisation
    """
    result = current.copy()
    
    # 1. Correction colorimétrique globale
    result = _color_match(result, original)
    
    # 2. Lissage des transitions aux bords du visage
    result = _smooth_face_transitions(result, original, landmarks)
    
    # 3. Harmonisation des textures
    result = _harmonize_textures(result, original)
    
    # 4. Ajustements globaux subtils
    result = adjust_brightness_contrast(result, brightness=2, contrast=5)
    
    # 5. Réduction de bruit très légère
    result = cv2.medianBlur(result, 3)
    
    # 6. Accentuation des contours très légère
    kernel = np.array([[-1, -1, -1],
                      [-1,  9, -1],
                      [-1, -1, -1]]) * 0.05
    result = cv2.filter2D(result, -1, kernel)
    
    return result

def _color_match(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Ajuste les couleurs de la source pour correspondre à la cible
    """
    # Calculer les statistiques colorimétriques
    src_mean = np.mean(source.reshape(-1, 3), axis=0)
    tgt_mean = np.mean(target.reshape(-1, 3), axis=0)
    
    src_std = np.std(source.reshape(-1, 3), axis=0)
    tgt_std = np.std(target.reshape(-1, 3), axis=0)
    
    # Éviter la division par zéro
    src_std = np.maximum(src_std, 1e-6)
    tgt_std = np.maximum(tgt_std, 1e-6)
    
    # Correction colorimétrique (matching de moyenne et écart-type)
    result = source.astype(np.float32)
    
    # Normaliser
    result = (result - src_mean) / src_std
    
    # Appliquer la statistique cible
    result = result * tgt_std + tgt_mean
    
    # Limiter les valeurs
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result

def _smooth_face_transitions(current: np.ndarray, original: np.ndarray,
                            landmarks: Dict) -> np.ndarray:
    """
    Adoucit les transitions aux bords du visage
    """
    if 'face_contour' not in landmarks:
        return current
    
    h, w = current.shape[:2]
    
    # Créer un masque pour le visage
    face_mask = np.zeros((h, w), dtype=np.uint8)
    face_points = np.array(landmarks['face_contour'], dtype=np.int32)
    cv2.fillPoly(face_mask, [face_points], 255)
    
    # Dilater et éroder pour créer une zone de transition
    kernel_size = 21
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    dilated = cv2.dilate(face_mask, kernel, iterations=1)
    eroded = cv2.erode(face_mask, kernel, iterations=1)
    
    # Zone de transition = bordure du visage
    transition_mask = cv2.subtract(dilated, eroded)
    
    if transition_mask.sum() == 0:
        return current
    
    # Adoucir le masque de transition
    transition_blur = smooth_mask(transition_mask, kernel_size=51)
    transition_normalized = transition_blur.astype(np.float32) / 255.0
    
    # Mélanger l'original et le transformé dans la zone de transition
    mask_3d = np.stack([transition_normalized] * 3, axis=2)
    result = (original * mask_3d + current * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _harmonize_textures(current: np.ndarray, original: np.ndarray) -> np.ndarray:
    """
    Harmonise les textures entre l'image transformée et l'originale
    """
    # Extraire les détails de texture
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    
    # Calculer les différences de texture
    diff_texture = cv2.absdiff(original_gray, current_gray)
    
    # Seuiller pour identifier les zones où la texture a trop changé
    _, texture_mask = cv2.threshold(diff_texture, 15, 255, cv2.THRESH_BINARY)
    
    if texture_mask.sum() == 0:
        return current
    
    # Appliquer un flou adaptatif aux zones problématiques
    texture_mask_blur = smooth_mask(texture_mask, kernel_size=15)
    texture_normalized = texture_mask_blur.astype(np.float32) / 255.0
    
    # Créer une version légèrement floutée pour harmoniser
    blurred_current = cv2.GaussianBlur(current, (5, 5), 0.5)
    
    # Mélanger
    mask_3d = np.stack([texture_normalized] * 3, axis=2)
    result = (blurred_current * mask_3d + current * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _apply_final_touches(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Applique les touches finales de post-traitement
    """
    result = image.copy()
    
    # Ajustement automatique de la balance des blancs
    result = _auto_white_balance(result, reference)
    
    # Légère augmentation de la netteté
    kernel_sharpen = np.array([[0, -0.5, 0],
                              [-0.5, 3, -0.5],
                              [0, -0.5, 0]]) * 0.3
    result = cv2.filter2D(result, -1, kernel_sharpen)
    
    # Ajustement très subtil de la saturation
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    s = s.astype(np.float32)
    s = s * 1.05  # +5% de saturation
    s = np.clip(s, 0, 255).astype(np.uint8)
    
    hsv_adj = cv2.merge([h, s, v])
    result = cv2.cvtColor(hsv_adj, cv2.COLOR_HSV2BGR)
    
    return result

def _auto_white_balance(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Ajuste automatiquement la balance des blancs
    """
    # Calculer les canaux moyens
    img_mean = np.mean(image.reshape(-1, 3), axis=0)
    ref_mean = np.mean(reference.reshape(-1, 3), axis=0)
    
    # Éviter la division par zéro
    ref_mean = np.maximum(ref_mean, 1)
    
    # Calculer les ratios de correction
    ratios = ref_mean / img_mean
    
    # Limiter les corrections (pas plus de ±20%)
    ratios = np.clip(ratios, 0.8, 1.2)
    
    # Appliquer la correction
    result = image.astype(np.float32) * ratios
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result

def create_final_blend(transformations: Dict[str, np.ndarray], 
                      original: np.ndarray, landmarks: Dict) -> np.ndarray:
    """
    Crée un mélange final avec pondération par région (version alternative)
    
    Args:
        transformations: Dictionnaire {region_name: transformed_image}
        original: Image originale
        landmarks: Dictionnaire de landmarks
        
    Returns:
        Image finale
    """
    h, w = original.shape[:2]
    result = original.copy()
    
    # Poids par région
    region_weights = {
        'eyes': 0.8,
        'lips': 0.7,
        'skin': 0.4,
        'hair': 0.6,
        'makeup': 0.5
    }
    
    # Créer un accumulateur pour le mélange pondéré
    accumulator = np.zeros((h, w, 3), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    
    for region_name, transformed in transformations.items():
        weight = region_weights.get(region_name, 0.5)
        
        # Créer un masque pour cette région
        region_mask = _create_region_mask(region_name, landmarks, (h, w))
        
        if region_mask.sum() == 0:
            continue
        
        # Adoucir le masque
        mask_blur = smooth_mask(region_mask, kernel_size=21)
        mask_normalized = mask_blur.astype(np.float32) / 255.0 * weight
        
        # Ajouter au mélange pondéré
        accumulator += transformed.astype(np.float32) * mask_normalized[:, :, np.newaxis]
        weight_sum += mask_normalized
    
    # Normaliser (éviter la division par zéro)
    weight_sum = np.maximum(weight_sum, 1e-6)
    blended = (accumulator / weight_sum[:, :, np.newaxis]).astype(np.uint8)
    
    # Combiner avec l'original là où il n'y a pas de transformation
    overall_mask = np.clip(weight_sum, 0, 1)
    overall_mask_3d = np.stack([overall_mask] * 3, axis=2)
    
    final = (blended * overall_mask_3d + 
             original * (1 - overall_mask_3d)).astype(np.uint8)
    
    # Harmonisation finale
    final = _final_harmonization(final, original, landmarks)
    
    return final

def _create_region_mask(region_name: str, landmarks: Dict, 
                       image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Crée un masque pour une région spécifique
    """
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if region_name == 'eyes':
        if 'left_eye' in landmarks and 'right_eye' in landmarks:
            left_mask = _points_to_mask(landmarks['left_eye'], (h, w))
            right_mask = _points_to_mask(landmarks['right_eye'], (h, w))
            mask = cv2.bitwise_or(left_mask, right_mask)
    
    elif region_name == 'lips':
        if 'lips_outer' in landmarks:
            outer_mask = _points_to_mask(landmarks['lips_outer'], (h, w))
            if 'lips_inner' in landmarks:
                inner_mask = _points_to_mask(landmarks['lips_inner'], (h, w))
                mask = cv2.subtract(outer_mask, inner_mask)
            else:
                mask = outer_mask
    
    elif region_name == 'skin':
        if 'face_contour' in landmarks:
            mask = _points_to_mask(landmarks['face_contour'], (h, w))
    
    elif region_name == 'hair':
        # Masque approximatif pour les cheveux
        if 'forehead' in landmarks:
            forehead_y = min(p[1] for p in landmarks['forehead'])
            # Zone au-dessus du front
            mask[:max(0, int(forehead_y * 0.5)), :] = 255
    
    elif region_name == 'makeup':
        # Masque pour les zones de maquillage (joues, paupières)
        if 'face_contour' in landmarks and 'left_eye' in landmarks and 'right_eye' in landmarks:
            # Joues approximatives
            contour = landmarks['face_contour']
            if len(contour) >= 17:
                # Joue gauche
                left_cheek = [contour[2], contour[3], 
                             (contour[2][0] - 20, contour[2][1]),
                             (contour[3][0] - 15, contour[3][1] + 20)]
                # Joue droite
                right_cheek = [contour[14], contour[13],
                              (contour[14][0] + 20, contour[14][1]),
                              (contour[13][0] + 15, contour[13][1] + 20)]
                
                left_mask = _points_to_mask(left_cheek, (h, w))
                right_mask = _points_to_mask(right_cheek, (h, w))
                mask = cv2.bitwise_or(left_mask, right_mask)
    
    return mask

def _points_to_mask(points: List[Tuple[int, int]], 
                   image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Convertit une liste de points en masque
    """
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if len(points) >= 3:
        points_array = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 255)
    
    return mask