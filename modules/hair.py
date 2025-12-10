"""
Ajout de cheveux féminins au visage
"""

import cv2
import numpy as np
import os
import random
from typing import Dict, Tuple, Optional, List
from .utils import seamless_blend, create_mask_from_polygon, smooth_mask

def apply_female_hair(image: np.ndarray, landmarks: Dict, 
                      hair_template: Optional[str] = None,
                      intensity: float = 0.8) -> np.ndarray:
    """
    Ajoute des cheveux féminins au visage
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        hair_template: Chemin vers le template de cheveux
        intensity: Intensité du mélange (0.0-1.0)
        
    Returns:
        Image avec cheveux ajoutés
    """
    if image is None or image.size == 0:
        return image
    
    result = image.copy()
    
    # Si un template est fourni, l'utiliser
    if hair_template and os.path.exists(hair_template):
        try:
            result = _apply_hair_template(result, landmarks, hair_template, intensity)
        except Exception as e:
            print(f"Erreur avec template de cheveux: {e}")
            # Fallback: cheveux synthétiques
            result = _generate_synthetic_hair(result, landmarks, intensity)
    else:
        # Générer des cheveux synthétiques
        result = _generate_synthetic_hair(result, landmarks, intensity)
    
    return result

def _apply_hair_template(image: np.ndarray, landmarks: Dict, 
                         template_path: str, intensity: float) -> np.ndarray:
    """
    Applique un template de cheveux
    """
    # Charger le template avec canal alpha
    hair = cv2.imread(template_path, cv2.IMREAD_UNCHANGED)
    if hair is None:
        print(f"Avertissement: Impossible de charger le template: {template_path}")
        return image
    
    # Vérifier les landmarks nécessaires
    if 'forehead' not in landmarks or 'left_eyebrow' not in landmarks or 'right_eyebrow' not in landmarks:
        print("Avertissement: Landmarks insuffisants pour positionner les cheveux")
        return image
    
    forehead_points = landmarks['forehead']
    left_brow = landmarks['left_eyebrow'][0]
    right_brow = landmarks['right_eyebrow'][-1]
    
    # Calculer la largeur du front
    forehead_width = abs(right_brow[0] - left_brow[0])
    
    # Calculer la hauteur du front
    forehead_y = min(p[1] for p in forehead_points)
    brow_y = max(left_brow[1], right_brow[1])
    forehead_height = brow_y - forehead_y
    
    # Calculer les dimensions pour le template
    target_width = int(forehead_width * 1.8)  # Plus large que le front
    aspect_ratio = hair.shape[0] / hair.shape[1]
    target_height = int(target_width * aspect_ratio)
    
    # Redimensionner le template
    hair_resized = cv2.resize(hair, (target_width, target_height))
    
    # Positionner les cheveux
    x_pos = int((left_brow[0] + right_brow[0]) // 2 - target_width // 2)
    y_pos = int(forehead_y - target_height * 0.6)  # Commencer au-dessus du front
    
    # Vérifier les limites de l'image
    h, w = image.shape[:2]
    x_pos = max(0, min(x_pos, w - target_width))
    y_pos = max(0, min(y_pos, h - target_height))
    
    # Appliquer les cheveux
    result = _blend_hair_template(image, hair_resized, (x_pos, y_pos), intensity)
    
    return result

def _blend_hair_template(background: np.ndarray, hair: np.ndarray, 
                         position: Tuple[int, int], intensity: float) -> np.ndarray:
    """
    Mélange un template de cheveux avec l'image
    """
    x, y = position
    h_hair, w_hair = hair.shape[:2]
    h_bg, w_bg = background.shape[:2]
    
    # S'assurer que la région d'intérêt est valide
    if x >= w_bg or y >= h_bg or x + w_hair <= 0 or y + h_hair <= 0:
        return background
    
    # Ajuster les coordonnées si le template dépasse de l'image
    x_start = max(0, x)
    y_start = max(0, y)
    x_end = min(w_bg, x + w_hair)
    y_end = min(h_bg, y + h_hair)
    
    # Extraire les régions correspondantes
    roi = background[y_start:y_end, x_start:x_end]
    hair_roi = hair[y_start-y:y_end-y, x_start-x:x_end-x]
    
    if hair_roi.size == 0 or roi.size == 0:
        return background
    
    # Gérer selon la présence d'un canal alpha
    if hair_roi.shape[2] == 4:  # Avec canal alpha
        # Séparer la couleur et l'alpha
        hair_rgb = hair_roi[:, :, :3]
        alpha = hair_roi[:, :, 3] / 255.0
        
        # Ajuster l'intensité
        alpha = alpha * intensity
        
        # Mélanger
        alpha_3d = np.stack([alpha] * 3, axis=2)
        blended = roi * (1 - alpha_3d) + hair_rgb * alpha_3d
    else:
        # Sans alpha, créer un masque basé sur la couleur
        hair_gray = cv2.cvtColor(hair_roi, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(hair_gray, 20, 255, cv2.THRESH_BINARY)
        
        # Adoucir le masque
        mask_blur = smooth_mask(mask, kernel_size=5)
        mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity
        
        # Mélanger
        mask_3d = np.stack([mask_normalized] * 3, axis=2)
        blended = roi * (1 - mask_3d) + hair_roi * mask_3d
    
    # Recoller dans l'image
    result = background.copy()
    result[y_start:y_end, x_start:x_end] = blended.astype(np.uint8)
    
    return result

def _generate_synthetic_hair(image: np.ndarray, landmarks: Dict, 
                            intensity: float) -> np.ndarray:
    """
    Génère des cheveux synthétiques
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    h, w = image.shape[:2]
    
    # Estimer la couleur des cheveux
    hair_color = _estimate_hair_color(image, landmarks)
    
    # Créer un masque pour la zone des cheveux
    hair_mask = _create_hair_mask(image.shape, landmarks)
    
    if hair_mask.sum() == 0:
        return result
    
    # Créer une texture de cheveux
    hair_texture = _create_hair_texture((h, w), hair_color, intensity)
    
    # Mélanger avec l'image originale
    mask_blur = smooth_mask(hair_mask, kernel_size=31)
    mask_normalized = mask_blur.astype(np.float32) / 255.0 * intensity
    
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    result = (hair_texture * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    # Ajouter des mèches individuelles pour plus de réalisme
    if intensity > 0.3:
        result = _add_hair_strands(result, landmarks, intensity * 0.4)
    
    return result

def _estimate_hair_color(image: np.ndarray, landmarks: Dict) -> Tuple[int, int, int]:
    """
    Estime la couleur des cheveux basée sur l'image
    """
    # Couleur par défaut (brun moyen)
    default_color = (40, 40, 60)  # BGR: brun
    
    if 'forehead' not in landmarks:
        return default_color
    
    # Échantillonner la couleur autour du front et des tempes
    samples = []
    forehead_points = landmarks['forehead']
    
    for (x, y) in forehead_points:
        # Prendre des points au-dessus du front
        for dy in range(5, 30, 5):
            sample_y = max(0, y - dy)
            if sample_y < image.shape[0]:
                samples.append(image[sample_y, x])
        
        # Prendre des points sur les côtés
        for dx in [-20, 20]:
            sample_x = max(0, min(image.shape[1] - 1, x + dx))
            samples.append(image[y, sample_x])
    
    if not samples:
        return default_color
    
    # Calculer la couleur moyenne
    avg_color = np.median(samples, axis=0)
    
    # Ajuster pour une couleur de cheveux plausible
    # Réduire la luminosité, augmenter légèrement le rouge/jaune
    hair_color = avg_color * 0.7
    
    # Ajuster les canaux pour une teinte plus naturelle
    hair_color[0] = hair_color[0] * 0.9   # Moins de bleu
    hair_color[1] = hair_color[1] * 1.1   # Plus de vert
    hair_color[2] = hair_color[2] * 1.2   # Plus de rouge
    
    # Limiter les valeurs
    hair_color = np.clip(hair_color, 0, 255)
    
    return tuple(hair_color.astype(int))

def _create_hair_mask(image_shape: Tuple[int, int], landmarks: Dict) -> np.ndarray:
    """
    Crée un masque pour la zone des cheveux
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if 'forehead' not in landmarks or 'left_eyebrow' not in landmarks or 'right_eyebrow' not in landmarks:
        return mask
    
    forehead_points = landmarks['forehead']
    left_brow = landmarks['left_eyebrow'][0]
    right_brow = landmarks['right_eyebrow'][-1]
    
    # Points pour le masque de cheveux (zone au-dessus et sur les côtés du front)
    hair_points = []
    
    # Point haut gauche (au-dessus du sourcil gauche)
    hair_points.append((max(0, left_brow[0] - 60), max(0, left_brow[1] - 100)))
    
    # Point haut centre (au-dessus du front)
    forehead_top = min(p[1] for p in forehead_points)
    hair_points.append((w // 2, max(0, forehead_top - 80)))
    
    # Point haut droit (au-dessus du sourcil droit)
    hair_points.append((min(w, right_brow[0] + 60), max(0, right_brow[1] - 100)))
    
    # Points bas (sur les côtés du visage)
    hair_points.append((min(w, right_brow[0] + 80), min(h, right_brow[1] + 100)))
    hair_points.append((max(0, left_brow[0] - 80), min(h, left_brow[1] + 100)))
    
    # Créer le masque
    if len(hair_points) >= 3:
        points_array = np.array(hair_points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 255)
    
    return mask

def _create_hair_texture(size: Tuple[int, int], base_color: Tuple[int, int, int], 
                        intensity: float) -> np.ndarray:
    """
    Crée une texture de cheveux synthétiques
    """
    h, w = size
    
    # Créer une image de base avec la couleur estimée
    texture = np.full((h, w, 3), base_color, dtype=np.uint8)
    
    if intensity < 0.2:
        return texture
    
    # Ajouter du bruit pour la texture
    # Bruit de haute fréquence (détails fins)
    noise_fine = np.random.randint(-15, 15, (h, w, 3), dtype=np.int16)
    texture = np.clip(texture.astype(np.int16) + noise_fine, 0, 255).astype(np.uint8)
    
    # Bruit de basse fréquence (variations de couleur)
    if h > 100 and w > 100:
        # Réduire la résolution pour le bruit basse fréquence
        low_h, low_w = h // 10, w // 10
        noise_low = np.random.randint(-25, 25, (low_h, low_w, 3), dtype=np.int16)
        
        # Agrandir à la taille originale
        noise_low_resized = cv2.resize(noise_low.astype(np.float32), (w, h), 
                                      interpolation=cv2.INTER_CUBIC)
        noise_low_resized = noise_low_resized.astype(np.int16)
        
        texture = np.clip(texture.astype(np.int16) + noise_low_resized, 0, 255).astype(np.uint8)
    
    # Ajouter des reflets (highlights)
    if intensity > 0.5:
        # Créer un gradient vertical pour les reflets
        y_gradient = np.linspace(0, 1, h).reshape(-1, 1)
        x_gradient = np.linspace(0, 1, w).reshape(1, -1)
        
        # Combiner les gradients pour un effet naturel
        gradient = (y_gradient * 0.7 + x_gradient * 0.3) * 0.3
        
        # Ajouter les reflets
        highlight_strength = 30 * intensity
        highlight = (gradient * highlight_strength).astype(np.int16)

        # Ajouter aux canaux avec des poids différents pour un effet chaud
        texture = texture.astype(np.int16)
        texture[:, :, 0] += (highlight * 0.8).astype(np.int16)  # Moins sur le bleu
        texture[:, :, 1] += (highlight * 1.0).astype(np.int16)  # Moyen sur le vert
        texture[:, :, 2] += (highlight * 1.2).astype(np.int16)  # Plus sur le rouge
        texture = np.clip(texture, 0, 255).astype(np.uint8)
    
    # Appliquer un flou très léger pour un aspect naturel
    kernel_size = max(1, int(3 * intensity))
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    texture = cv2.GaussianBlur(texture, (kernel_size, kernel_size), 0)
    
    return texture

def _add_hair_strands(image: np.ndarray, landmarks: Dict, 
                      intensity: float) -> np.ndarray:
    """
    Ajoute des mèches de cheveux individuelles pour plus de réalisme
    """
    if intensity < 0.1:
        return image
    
    result = image.copy()
    h, w = image.shape[:2]
    
    if 'forehead' not in landmarks:
        return result
    
    # Position de départ approximative (haut du front)
    forehead_points = landmarks['forehead']
    start_y = min(p[1] for p in forehead_points)
    
    # Nombre de mèches basé sur l'intensité
    num_strands = int(15 * intensity)
    
    for _ in range(num_strands):
        try:
            # Position de départ aléatoire
            start_x = random.randint(w // 4, 3 * w // 4)
            
            # Longueur et épaisseur aléatoires
            length = random.randint(int(h * 0.2), int(h * 0.4))
            thickness = random.randint(1, 3)
            
            # Créer des points pour la mèche (légère courbe)
            points = []
            current_x = start_x
            current_y = max(0, start_y - random.randint(10, 50))
            
            for i in range(length):
                if current_y >= h:
                    break
                
                # Déplacement horizontal (courbe sinusoïdale)
                curve_amplitude = random.randint(5, 15)
                curve_frequency = random.uniform(0.05, 0.1)
                x_offset = int(curve_amplitude * np.sin(i * curve_frequency))
                
                # Déplacement vertical avec variation
                y_step = 1 + random.random() * 0.5
                
                points.append((current_x + x_offset, current_y))
                current_y += y_step
            
            if len(points) >= 2:
                # Couleur de la mèche (variation de la couleur de base)
                base_variation = random.randint(-20, 20)
                strand_color = (
                    max(0, min(255, 50 + base_variation)),
                    max(0, min(255, 50 + base_variation)),
                    max(0, min(255, 70 + base_variation))
                )
                
                # Dessiner la mèche
                for i in range(len(points) - 1):
                    pt1 = tuple(map(int, points[i]))
                    pt2 = tuple(map(int, points[i + 1]))
                    
                    # Dessiner avec antialiasing
                    cv2.line(result, pt1, pt2, strand_color, thickness, 
                            lineType=cv2.LINE_AA)
        
        except Exception as e:
            # Continuer avec les autres mèches en cas d'erreur
            continue
    
    return result