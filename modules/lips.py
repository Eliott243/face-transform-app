"""
Transformation des lèvres masculines vers un aspect féminin
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
from .utils import create_mask_from_polygon, warp_affine, smooth_mask

def feminize_lips(image: np.ndarray, landmarks: Dict, 
                  intensity: float = 0.7) -> np.ndarray:
    """
    Transforme les lèvres pour un aspect plus féminin
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        intensity: Intensité de la transformation (0.0 à 1.0)
        
    Returns:
        Image avec lèvres transformées
    """
    result = image.copy()
    
    # Vérifier la présence des landmarks des lèvres
    if 'lips_outer' not in landmarks or 'lips_inner' not in landmarks:
        print("Avertissement: Landmarks des lèvres non détectés")
        return result
    
    outer_points = landmarks['lips_outer']
    inner_points = landmarks['lips_inner']
    
    if len(outer_points) < 3 or len(inner_points) < 3:
        print("Avertissement: Pas assez de points pour les lèvres")
        return result
    
    try:
        # 1. Agrandissement des lèvres
        result = _enlarge_lips(result, outer_points, inner_points, intensity)
        
        # 2. Adoucissement de la forme
        result = _soften_lip_shape(result, outer_points, intensity * 0.5)
        
        # 3. Recoloration
        result = _recolor_lips(result, outer_points, inner_points, intensity)
        
        # 4. Ajout de brillance (optionnel)
        if intensity > 0.3:
            result = _add_lip_gloss(result, outer_points, intensity * 0.5)
        
        return result
        
    except Exception as e:
        print(f"Erreur transformation lèvres: {e}")
        return image

def _enlarge_lips(image: np.ndarray, outer_points: List[Tuple[int, int]], 
                  inner_points: List[Tuple[int, int]], intensity: float) -> np.ndarray:
    """
    Agrandit légèrement les lèvres
    """
    # Calculer le centre des lèvres
    all_points = outer_points + inner_points
    center = np.mean(all_points, axis=0)
    
    # Facteur d'agrandissement (0-10%)
    scale = 1.0 + (intensity * 0.1)
    
    # Agrandir les lèvres externes
    new_outer_points = []
    for (x, y) in outer_points:
        dx = x - center[0]
        dy = y - center[1]
        new_x = center[0] + dx * scale
        new_y = center[1] + dy * scale
        new_outer_points.append((new_x, new_y))
    
    # Agrandir les lèvres internes (plus faiblement)
    scale_inner = 1.0 + (intensity * 0.05)  # 0-5% pour l'intérieur
    new_inner_points = []
    for (x, y) in inner_points:
        dx = x - center[0]
        dy = y - center[1]
        new_x = center[0] + dx * scale_inner
        new_y = center[1] + dy * scale_inner
        new_inner_points.append((new_x, new_y))
    
    # Créer le masque complet des lèvres (extérieur - intérieur)
    outer_mask = create_mask_from_polygon(image.shape[:2], new_outer_points)
    inner_mask = create_mask_from_polygon(image.shape[:2], new_inner_points)
    
    # Masque final = zone entre les deux contours
    lip_mask = cv2.subtract(outer_mask, inner_mask)
    
    # Appliquer l'agrandissement par warping (seulement si assez de points)
    if len(outer_points) >= 3 and len(new_outer_points) >= 3:
        # Sélectionner 3 points stratégiques
        pts_array = np.array(outer_points, dtype=np.float32)
        new_pts_array = np.array(new_outer_points, dtype=np.float32)
        
        # Prendre: point le plus à gauche, le plus à droite, et un point du bas
        left_idx = pts_array[:, 0].argmin()
        right_idx = pts_array[:, 0].argmax()
        
        # Chercher un point du bas (éviter les coins)
        bottom_candidates = []
        for i, (x, y) in enumerate(pts_array):
            if y > np.mean(pts_array[:, 1]) + 5:  # Points du bas
                if abs(x - pts_array[left_idx][0]) > 10 and abs(x - pts_array[right_idx][0]) > 10:
                    bottom_candidates.append((i, y))
        
        if bottom_candidates:
            bottom_idx = max(bottom_candidates, key=lambda x: x[1])[0]
        else:
            bottom_idx = pts_array[:, 1].argmax()
        
        src_tri = np.array([
            pts_array[left_idx],
            pts_array[right_idx],
            pts_array[bottom_idx]
        ], dtype=np.float32)
        
        dst_tri = np.array([
            new_pts_array[left_idx],
            new_pts_array[right_idx],
            new_pts_array[bottom_idx]
        ], dtype=np.float32)
        
        # Appliquer la transformation
        warped = warp_affine(image, src_tri, dst_tri, image.shape[:2])
        
        # Mélanger avec masque adouci
        mask_blur = smooth_mask(lip_mask, kernel_size=9)
        mask_normalized = mask_blur.astype(np.float32) / 255.0
        mask_3d = np.stack([mask_normalized] * 3, axis=2)
        
        result = (warped * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
        return result
    
    return image

def _soften_lip_shape(image: np.ndarray, outer_points: List[Tuple[int, int]], 
                     intensity: float) -> np.ndarray:
    """
    Adoucit la forme des lèvres
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Créer un masque des lèvres
    mask = create_mask_from_polygon(image.shape[:2], outer_points)
    
    # Appliquer un flou directionnel pour adoucir les contours
    kernel_size = int(3 + intensity * 7)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Flou gaussien doux
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    # Créer un masque pour les bords des lèvres
    kernel_erode = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel_erode, iterations=1)
    edge_mask = cv2.subtract(mask, eroded)
    
    # Adoucir le masque de bord
    edge_mask_blur = smooth_mask(edge_mask, kernel_size=7)
    mask_normalized = edge_mask_blur.astype(np.float32) / 255.0 * intensity
    
    # Mélanger seulement sur les bords
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    result = (blurred * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _recolor_lips(image: np.ndarray, outer_points: List[Tuple[int, int]], 
                  inner_points: List[Tuple[int, int]], intensity: float) -> np.ndarray:
    """
    Recolorie les lèvres avec des tons féminins
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Créer le masque complet des lèvres
    outer_mask = create_mask_from_polygon(image.shape[:2], outer_points)
    inner_mask = create_mask_from_polygon(image.shape[:2], inner_points)
    lip_mask = cv2.subtract(outer_mask, inner_mask)
    
    # Couleurs féminines (BGR)
    lip_colors = [
        (100, 100, 255),   # Rose clair
        (80, 120, 255),    # Rose corail
        (60, 60, 220),     # Rouge doux
        (140, 80, 200),    # Mauve
        (50, 150, 255),    # Orange pêche
    ]
    
    # Sélectionner une couleur basée sur l'intensité
    color_idx = min(int(intensity * (len(lip_colors) - 1)), len(lip_colors) - 1)
    lip_color = lip_colors[color_idx]
    
    # Analyser la couleur originale des lèvres
    lip_region = cv2.bitwise_and(image, image, mask=lip_mask)
    y_indices, x_indices = np.where(lip_mask > 0)
    
    if len(y_indices) > 0:
        # Échantillonner la couleur moyenne des lèvres
        samples = []
        for y, x in zip(y_indices[:100], x_indices[:100]):  # Prendre 100 échantillons
            samples.append(image[y, x])
        
        if samples:
            original_avg = np.mean(samples, axis=0)
            # Mélanger la nouvelle couleur avec l'originale
            blend_factor = intensity * 0.6  # 0-60% de recoloriage
            target_color = (
                original_avg * (1 - blend_factor) + 
                np.array(lip_color) * blend_factor
            )
            
            # Créer une couche de couleur
            color_layer = np.full_like(image, target_color)
            
            # Mélanger avec l'original
            mask_blur = smooth_mask(lip_mask, kernel_size=11)
            mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity
            
            mask_3d = np.stack([mask_normalized] * 3, axis=2)
            result = (color_layer * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _add_lip_gloss(image: np.ndarray, outer_points: List[Tuple[int, int]], 
                   intensity: float) -> np.ndarray:
    """
    Ajoute de la brillance aux lèvres (effet gloss)
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Créer un masque pour les lèvres
    lip_mask = create_mask_from_polygon(image.shape[:2], outer_points)
    
    # Créer un gradient vertical pour la brillance
    h, w = image.shape[:2]
    y_indices, x_indices = np.where(lip_mask > 0)
    
    if len(y_indices) == 0:
        return result
    
    # Trouver le haut et le bas des lèvres
    y_min, y_max = y_indices.min(), y_indices.max()
    lip_height = y_max - y_min
    
    # Créer un masque de brillance (gradient vertical)
    gloss_mask = np.zeros((h, w), dtype=np.float32)
    
    # Plus brillant en haut, moins en bas
    for y, x in zip(y_indices, x_indices):
        # Position relative dans les lèvres (0 = haut, 1 = bas)
        rel_pos = (y - y_min) / max(lip_height, 1)
        # Fonction de brillance: plus fort en haut, diminue vers le bas
        gloss_value = np.clip(1.0 - rel_pos * 1.5, 0, 1) * intensity
        gloss_mask[y, x] = gloss_value
    
    # Appliquer la brillance en augmentant la luminosité en HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    
    # Augmenter la valeur (luminosité) là où il y a de la brillance
    v_float = v_channel.astype(np.float32)
    v_float += gloss_mask * 40  # Jusqu'à +40 en luminosité
    v_float = np.clip(v_float, 0, 255)
    v_channel = v_float.astype(np.uint8)
    
    # Augmenter légèrement la saturation pour un effet plus vibrant
    s_float = s_channel.astype(np.float32)
    s_float += gloss_mask * 20  # Jusqu'à +20 en saturation
    s_float = np.clip(s_float, 0, 255)
    s_channel = s_float.astype(np.uint8)
    
    # Fusionner et reconvertir
    hsv_gloss = cv2.merge([h_channel, s_channel, v_channel])
    gloss_image = cv2.cvtColor(hsv_gloss, cv2.COLOR_HSV2BGR)
    
    # Mélanger avec l'original
    gloss_mask_3d = np.stack([gloss_mask] * 3, axis=2)
    result = (gloss_image * gloss_mask_3d + image * (1 - gloss_mask_3d)).astype(np.uint8)
    
    return result

def replace_lips_with_template(image: np.ndarray, landmarks: Dict, 
                               template_path: str, intensity: float = 0.8) -> np.ndarray:
    """
    Remplace les lèvres par un template féminin
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        template_path: Chemin vers l'image du template (PNG avec transparence)
        intensity: Intensité du mélange
        
    Returns:
        Image avec lèvres remplacées
    """
    result = image.copy()
    
    if 'lips_outer' not in landmarks:
        print("Avertissement: Landmarks des lèvres non détectés")
        return result
    
    # Charger le template avec transparence
    template = cv2.imread(template_path, cv2.IMREAD_UNCHANGED)
    if template is None:
        print(f"Avertissement: Impossible de charger le template: {template_path}")
        return result
    
    outer_points = landmarks['lips_outer']
    
    # Calculer le bounding box des lèvres
    pts = np.array(outer_points)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    
    # Ajouter un peu de marge
    margin = 5
    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(image.shape[1], int(x_max) + margin)
    y_max = min(image.shape[0], int(y_max) + margin)
    
    lip_width = x_max - x_min
    lip_height = y_max - y_min
    
    if lip_width <= 0 or lip_height <= 0:
        return result
    
    # Redimensionner le template pour correspondre aux lèvres
    template_resized = cv2.resize(template, (lip_width, lip_height))
    
    # Région d'intérêt dans l'image
    roi = result[y_min:y_max, x_min:x_max]
    
    if template_resized.shape[2] == 4:  # Avec canal alpha
        # Séparer la couleur et l'alpha
        template_rgb = template_resized[:, :, :3]
        alpha = template_resized[:, :, 3] / 255.0
        
        # Ajuster l'intensité
        alpha = alpha * intensity
        
        # Mélanger
        alpha_3d = np.stack([alpha] * 3, axis=2)
        blended = roi * (1 - alpha_3d) + template_rgb * alpha_3d
    else:
        # Sans alpha, créer un masque basé sur la luminosité
        template_gray = cv2.cvtColor(template_resized, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(template_gray, 10, 255, cv2.THRESH_BINARY)
        mask = mask.astype(np.float32) / 255.0 * intensity
        
        # Mélanger
        mask_3d = np.stack([mask] * 3, axis=2)
        blended = roi * (1 - mask_3d) + template_resized * mask_3d
    
    # Recoller dans l'image
    result[y_min:y_max, x_min:x_max] = blended.astype(np.uint8)
    
    return result