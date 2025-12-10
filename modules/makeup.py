"""
Application de maquillage féminin
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
from .utils import create_mask_from_polygon, smooth_mask

def apply_makeup(image: np.ndarray, landmarks: Dict, 
                 intensity: float = 0.7) -> np.ndarray:
    """
    Applique du maquillage féminin
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        intensity: Intensité du maquillage (0.0 à 1.0)
        
    Returns:
        Image avec maquillage
    """
    if image is None or image.size == 0:
        return image
    
    result = image.copy()
    
    # Appliquer les différentes étapes de maquillage
    try:
        # 1. Lissage de peau léger
        result = _smooth_skin(result, intensity * 0.3)
        
        # 2. Fond de teint (très subtil)
        result = _apply_foundation(result, landmarks, intensity * 0.4)
        
        # 3. Blush sur les joues
        result = _apply_blush(result, landmarks, intensity * 0.6)
        
        # 4. Fard à paupières
        result = _apply_eyeshadow(result, landmarks, intensity * 0.5)
        
        # 5. Eyeliner (optionnel)
        if intensity > 0.4:
            result = _apply_eyeliner(result, landmarks, intensity * 0.7)
        
        # 6. Effet de lumière/contour (optionnel)
        if intensity > 0.5:
            result = _apply_highlighting(result, landmarks, intensity * 0.3)
        
        return result
        
    except Exception as e:
        print(f"Erreur application maquillage: {e}")
        return image

def _smooth_skin(image: np.ndarray, intensity: float) -> np.ndarray:
    """
    Lisse la peau avec un filtre bilatéral préservant les contours
    """
    if intensity < 0.1:
        return image
    
    # Filtre bilatéral (diamètre, sigma couleur, sigma espace)
    d = int(5 + intensity * 15)  # Diamètre: 5-20
    sigma_color = 25 + intensity * 50  # 25-75
    sigma_space = 25 + intensity * 50  # 25-75
    
    # Appliquer le filtre
    smoothed = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    # Mélanger avec l'original
    blend_ratio = intensity * 0.5  # 0-50% de lissage
    result = cv2.addWeighted(image, 1 - blend_ratio, 
                            smoothed, blend_ratio, 0)
    
    return result

def _apply_foundation(image: np.ndarray, landmarks: Dict, 
                      intensity: float) -> np.ndarray:
    """
    Applique un fond de teint très subtil
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Créer un masque pour le visage
    if 'face_contour' not in landmarks:
        return result
    
    face_mask = create_mask_from_polygon(image.shape[:2], landmarks['face_contour'])
    
    # Analyser la couleur moyenne de la peau
    face_region = cv2.bitwise_and(image, image, mask=face_mask)
    y_indices, x_indices = np.where(face_mask > 0)
    
    if len(y_indices) > 50:
        # Échantillonner la couleur de la peau
        samples = []
        for i in range(0, len(y_indices), 10):  # Prendre 1 échantillon sur 10
            y, x = y_indices[i], x_indices[i]
            samples.append(image[y, x])
        
        skin_color = np.median(samples, axis=0)
        
        # Créer une teinte légèrement plus claire et rosée
        foundation_color = skin_color.copy()
        foundation_color[0] = foundation_color[0] * 0.95  # Un peu moins de bleu
        foundation_color[1] = foundation_color[1] * 0.90  # Un peu moins de vert
        foundation_color[2] = foundation_color[2] * 1.05  # Un peu plus de rouge
        
        # Créer une couche de fond de teint
        foundation_layer = np.full_like(image, foundation_color)
        
        # Adoucir le masque
        mask_blur = smooth_mask(face_mask, kernel_size=51)
        mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity * 0.3
        
        # Mélanger très subtilement
        mask_3d = np.stack([mask_normalized] * 3, axis=2)
        result = (foundation_layer * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _apply_blush(image: np.ndarray, landmarks: Dict, 
                 intensity: float) -> np.ndarray:
    """
    Applique du blush sur les joues
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Définir les zones approximatives des joues
    cheek_zones = []
    
    if 'face_contour' in landmarks and len(landmarks['face_contour']) >= 16:
        # Points approximatifs pour les joues
        contour = landmarks['face_contour']
        
        # Joue gauche (points ~1-4 du contour)
        if len(contour) >= 5:
            left_cheek = [
                contour[1],
                contour[2],
                contour[3],
                (contour[1][0] - 15, contour[1][1] - 5),
                (contour[3][0] - 10, contour[3][1] + 10)
            ]
            cheek_zones.append(left_cheek)
        
        # Joue droite (points ~13-16 du contour)
        if len(contour) >= 17:
            right_cheek = [
                contour[13],
                contour[14],
                contour[15],
                (contour[15][0] + 15, contour[15][1] - 5),
                (contour[13][0] + 10, contour[13][1] + 10)
            ]
            cheek_zones.append(right_cheek)
    
    if not cheek_zones:
        return result
    
    # Couleur de blush (rose subtil en BGR)
    blush_color = np.array([150, 100, 200])  # Rose doux
    
    for cheek_points in cheek_zones:
        # Créer le masque de la joue
        cheek_mask = create_mask_from_polygon(image.shape[:2], cheek_points)
        
        # Adoucir considérablement le masque
        cheek_mask_blur = smooth_mask(cheek_mask, kernel_size=41)
        cheek_mask_normalized = cheek_mask_blur.astype(np.float32) / 255.0
        
        # Créer la couche de blush
        blush_layer = np.full_like(image, blush_color)
        
        # Mélanger subtilement (15-30% d'intensité)
        blend_intensity = intensity * 0.3
        mask_3d = np.stack([cheek_mask_normalized] * 3, axis=2) * blend_intensity
        
        result = (blush_layer * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _apply_eyeshadow(image: np.ndarray, landmarks: Dict, 
                     intensity: float) -> np.ndarray:
    """
    Applique du fard à paupières subtil
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    if 'left_eye' not in landmarks or 'right_eye' not in landmarks:
        return result
    
    # Couleurs de fard à paupières subtiles (BGR)
    eyeshadow_colors = [
        (180, 150, 220),  # Mauve très clair
        (170, 180, 230),  # Rose pâle
        (150, 140, 180),  # Brun clair
        (140, 130, 160),  # Gris taupe
    ]
    
    # Sélectionner une couleur basée sur l'intensité
    color_idx = min(int(intensity * (len(eyeshadow_colors) - 1)), len(eyeshadow_colors) - 1)
    eyeshadow_color = eyeshadow_colors[color_idx]
    
    for eye_key in ['left_eye', 'right_eye']:
        eye_points = landmarks[eye_key]
        
        if len(eye_points) < 6:
            continue
        
        # Calculer le centre et la taille de l'œil
        eye_center = np.mean(eye_points, axis=0)
        eye_radius = np.mean(np.linalg.norm(eye_points - eye_center, axis=1))
        
        # Créer une zone étendue au-dessus de l'œil pour le fard
        eyeshadow_points = []
        for (x, y) in eye_points:
            dx = x - eye_center[0]
            dy = y - eye_center[1]
            
            # Étendre davantage vers le haut
            if dy < 0:  # Points du haut
                scale = 1.8
            else:       # Points du bas
                scale = 1.2
            
            new_x = eye_center[0] + dx * scale
            new_y = eye_center[1] + dy * scale - eye_radius * 0.3
            eyeshadow_points.append((new_x, new_y))
        
        # Créer le masque
        if len(eyeshadow_points) >= 3:
            eyeshadow_mask = create_mask_from_polygon(image.shape[:2], eyeshadow_points)
            
            # Créer la couche de couleur
            color_layer = np.full_like(image, eyeshadow_color)
            
            # Adoucir le masque
            mask_blur = smooth_mask(eyeshadow_mask, kernel_size=21)
            mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity * 0.4
            
            # Mélanger subtilement
            mask_3d = np.stack([mask_normalized] * 3, axis=2)
            result = (color_layer * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result

def _apply_eyeliner(image: np.ndarray, landmarks: Dict, 
                    intensity: float) -> np.ndarray:
    """
    Applique un eyeliner très subtil
    """
    if intensity < 0.2:
        return image
    
    result = image.copy()
    
    for eye_key in ['left_eye', 'right_eye']:
        if eye_key not in landmarks:
            continue
        
        eye_points = landmarks[eye_key]
        if len(eye_points) < 12:
            continue
        
        # Tracer une ligne très fine sur la paupière supérieure
        # Identifier les points supérieurs de l'œil
        pts_array = np.array(eye_points)
        
        # Trier par coordonnée Y (du haut vers le bas)
        sorted_by_y = pts_array[pts_array[:, 1].argsort()]
        
        # Prendre les 4-6 points les plus hauts
        upper_points = sorted_by_y[:min(6, len(sorted_by_y))]
        
        # Trier ces points par X (de gauche à droite)
        upper_points = upper_points[upper_points[:, 0].argsort()]
        
        if len(upper_points) >= 2:
            # Dessiner une ligne courbe très fine
            color = (30, 30, 30)  # Gris très foncé (presque noir)
            thickness = max(1, int(intensity * 1.5))  # 1-2 pixels
            
            # Dessiner des segments de ligne entre les points supérieurs
            for i in range(len(upper_points) - 1):
                pt1 = tuple(map(int, upper_points[i]))
                pt2 = tuple(map(int, upper_points[i + 1]))
                cv2.line(result, pt1, pt2, color, thickness)
            
            # Optionnel: ajouter un petit wing à l'extrémité externe
            if len(upper_points) >= 3 and intensity > 0.6:
                outer_point = tuple(map(int, upper_points[-1]))
                wing_length = int(5 * intensity)
                wing_point = (outer_point[0] + wing_length, outer_point[1] - wing_length // 2)
                cv2.line(result, outer_point, wing_point, color, thickness)
    
    return result

def _apply_highlighting(image: np.ndarray, landmarks: Dict, 
                       intensity: float) -> np.ndarray:
    """
    Applique des effets de lumière/contour subtils
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    
    # Zones à illuminer: pommettes, arc de cupidon, centre du front
    highlight_points = []
    
    # Pommettes (approximatives)
    if 'face_contour' in landmarks and len(landmarks['face_contour']) >= 8:
        contour = landmarks['face_contour']
        
        # Pommette gauche
        if len(contour) >= 3:
            left_cheekbone = (
                (contour[2][0] + contour[3][0]) // 2,
                max(0, (contour[2][1] + contour[3][1]) // 2 - 10)
            )
            highlight_points.append(left_cheekbone)
        
        # Pommette droite
        if len(contour) >= 15:
            right_cheekbone = (
                (contour[14][0] + contour[13][0]) // 2,
                max(0, (contour[14][1] + contour[13][1]) // 2 - 10)
            )
            highlight_points.append(right_cheekbone)
    
    # Arc de cupidon (centre de la lèvre supérieure)
    if 'lips_outer' in landmarks and len(landmarks['lips_outer']) >= 10:
        lips = landmarks['lips_outer']
        cupid_bow = lips[len(lips) // 2]
        highlight_points.append((cupid_bow[0], max(0, cupid_bow[1] - 5)))
    
    # Centre du front (approximatif)
    if 'forehead' in landmarks and len(landmarks['forehead']) >= 2:
        forehead = landmarks['forehead'][1]
        highlight_points.append((forehead[0], max(0, forehead[1] - 5)))
    
    # Appliquer des points de lumière aux positions calculées
    for (x, y) in highlight_points:
        # Créer un masque circulaire pour le point de lumière
        h, w = image.shape[:2]
        y, x = int(y), int(x)
        
        # S'assurer que le point est dans l'image
        if 0 <= y < h and 0 <= x < w:
            # Créer un masque circulaire
            radius = int(10 + intensity * 5)
            highlight_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(highlight_mask, (x, y), radius, 255, -1)
            
            # Adoucir le masque
            mask_blur = smooth_mask(highlight_mask, kernel_size=radius * 2 + 1)
            mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity * 0.3
            
            # Éclaircir la zone
            brightened = cv2.add(image, np.array([15, 15, 15], dtype=np.uint8))
            
            # Mélanger
            mask_3d = np.stack([mask_normalized] * 3, axis=2)
            result = (brightened * mask_3d + result * (1 - mask_3d)).astype(np.uint8)
    
    return result