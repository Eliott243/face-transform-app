"""
Fonctions utilitaires pour le traitement d'images
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional

def load_image(path: str) -> np.ndarray:
    """
    Charge une image avec validation
    
    Args:
        path: Chemin de l'image
        
    Returns:
        Image en format BGR
        
    Raises:
        ValueError: Si l'image ne peut pas être chargée
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        # Essayer avec un autre encodage
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Impossible de charger l'image: {path}")
    
    return img

def save_image(image: np.ndarray, path: str) -> None:
    """
    Sauvegarde une image
    
    Args:
        image: Image à sauvegarder
        path: Chemin de destination
    """
    # S'assurer que le dossier existe
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    
    # Sauvegarder avec une qualité raisonnable
    cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 95])

def resize_image(image: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """
    Redimensionne l'image si trop grande
    
    Args:
        image: Image source
        max_dim: Dimension maximale (hauteur ou largeur)
        
    Returns:
        Image redimensionnée si nécessaire
    """
    if image is None:
        return image
    
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    
    # Calculer les nouvelles dimensions
    scale = max_dim / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Redimensionner avec interpolation de qualité
    resized = cv2.resize(image, (new_w, new_h), 
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    
    return resized

def extract_face_region(image: np.ndarray, landmarks: dict, 
                       padding: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrait la région du visage avec padding
    
    Args:
        image: Image source
        landmarks: Dictionnaire de landmarks
        padding: Padding autour du visage
    
    Returns:
        Tuple[region, mask]
    """
    h, w = image.shape[:2]
    
    # Créer le masque du visage
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if 'face_contour' not in landmarks:
        return image, mask
    
    # Points du contour du visage
    face_points = np.array(landmarks['face_contour'], dtype=np.int32)
    
    # Ajouter le front si disponible
    if 'forehead' in landmarks:
        forehead_points = np.array(landmarks['forehead'], dtype=np.int32)
        all_points = np.vstack([face_points, forehead_points])
    else:
        # Estimer le front
        if 'left_eyebrow' in landmarks and 'right_eyebrow' in landmarks:
            left_brow = landmarks['left_eyebrow'][0]
            right_brow = landmarks['right_eyebrow'][-1]
            
            forehead_points = np.array([
                [left_brow[0] - padding, max(0, left_brow[1] - padding * 2)],
                [right_brow[0] + padding, max(0, right_brow[1] - padding * 2)],
                right_brow,
                left_brow
            ], dtype=np.int32)
            
            all_points = np.vstack([face_points, forehead_points])
        else:
            all_points = face_points
    
    # Remplir le polygone
    cv2.fillPoly(mask, [all_points], 255)
    
    # Extraire la région avec bounding box
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return image, mask
    
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    
    # Ajouter du padding
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    
    # Extraire la région
    region = image[y_min:y_max, x_min:x_max]
    mask_region = mask[y_min:y_max, x_min:x_max]
    
    return region, mask_region

def warp_affine(src: np.ndarray, src_points: np.ndarray, 
                dst_points: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Applique une transformation affine entre deux ensembles de points
    
    Args:
        src: Image source
        src_points: Points source (3 points, shape: (3, 2))
        dst_points: Points destination (3 points, shape: (3, 2))
        image_shape: Shape de l'image de sortie (h, w)
        
    Returns:
        Image transformée
    """
    # Validation des points
    if len(src_points) < 3 or len(dst_points) < 3:
        return src
    
    # Prendre exactement 3 points pour la transformation affine
    src_tri = src_points[:3].astype(np.float32)
    dst_tri = dst_points[:3].astype(np.float32)
    
    # Calculer la matrice de transformation
    M = cv2.getAffineTransform(src_tri, dst_tri)
    
    # Appliquer la transformation
    warped = cv2.warpAffine(src, M, (image_shape[1], image_shape[0]),
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
    
    return warped

def seamless_blend(foreground: np.ndarray, background: np.ndarray, 
                  mask: np.ndarray, center: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Mélange transparent avec Poisson blending
    
    Args:
        foreground: Image avant-plan
        background: Image arrière-plan
        mask: Masque (0-255) définissant la région à mélanger
        center: Point central pour le blending (si None, calculé automatiquement)
        
    Returns:
        Image mélangée
    """
    # Convertir le masque en uint8
    mask_uint8 = mask.astype(np.uint8)
    if mask_uint8.max() <= 1:  # Si masque normalisé [0, 1]
        mask_uint8 = (mask_uint8 * 255).astype(np.uint8)
    
    # Calculer le centre automatiquement si non fourni
    if center is None:
        y_indices, x_indices = np.where(mask_uint8 > 127)
        if len(x_indices) > 0 and len(y_indices) > 0:
            center = (int(np.mean(x_indices)), int(np.mean(y_indices)))
        else:
            center = (background.shape[1] // 2, background.shape[0] // 2)
    
    # S'assurer que foreground et background ont la même taille
    if foreground.shape != background.shape:
        foreground = cv2.resize(foreground, (background.shape[1], background.shape[0]))
    
    # Appliquer le clonage seamless
    try:
        blended = cv2.seamlessClone(
            foreground,
            background,
            mask_uint8,
            center,
            cv2.NORMAL_CLONE
        )
    except cv2.error:
        # Fallback: blending alpha simple
        alpha = mask_uint8.astype(np.float32) / 255.0
        alpha_3d = np.stack([alpha] * 3, axis=2)
        blended = (foreground * alpha_3d + background * (1 - alpha_3d)).astype(np.uint8)
    
    return blended

def alpha_blend(src1: np.ndarray, src2: np.ndarray, 
                alpha: float = 0.5) -> np.ndarray:
    """
    Mélange alpha simple entre deux images
    
    Args:
        src1: Première image
        src2: Deuxième image
        alpha: Poids de src2 (0.0 = seulement src1, 1.0 = seulement src2)
        
    Returns:
        Image mélangée
    """
    return cv2.addWeighted(src1, 1 - alpha, src2, alpha, 0)

def create_mask_from_polygon(image_shape: Tuple[int, int], 
                            points: List[Tuple[int, int]]) -> np.ndarray:
    """
    Crée un masque à partir d'un polygone
    
    Args:
        image_shape: Shape de l'image (h, w)
        points: Liste de points définissant le polygone
        
    Returns:
        Masque binaire (0 ou 255)
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    
    if len(points) < 3:
        return mask
    
    points_array = np.array(points, dtype=np.int32)
    cv2.fillPoly(mask, [points_array], 255)
    
    return mask

def smooth_mask(mask: np.ndarray, kernel_size: int = 21) -> np.ndarray:
    """
    Adoucit les bords d'un masque
    
    Args:
        mask: Masque source
        kernel_size: Taille du noyau gaussien (doit être impair)
        
    Returns:
        Masque adouci
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    return cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

def adjust_brightness_contrast(image: np.ndarray, 
                              brightness: int = 0, 
                              contrast: int = 0) -> np.ndarray:
    """
    Ajuste la luminosité et le contraste
    
    Args:
        image: Image source
        brightness: Ajustement de luminosité (-255 à 255)
        contrast: Ajustement de contraste (-255 à 255)
        
    Returns:
        Image ajustée
    """
    result = image.copy()
    
    # Ajustement de luminosité
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        
        alpha = (highlight - shadow) / 255
        gamma = shadow
        result = cv2.convertScaleAbs(result, alpha=alpha, beta=gamma)
    
    # Ajustement de contraste
    if contrast != 0:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        result = cv2.addWeighted(result, alpha_c, result, 0, gamma_c)
    
    return result

def get_face_bounding_box(landmarks: dict, padding: int = 20) -> Tuple[int, int, int, int]:
    """
    Retourne le bounding box du visage
    
    Args:
        landmarks: Dictionnaire de landmarks
        padding: Padding à ajouter
        
    Returns:
        Tuple (x, y, w, h)
    """
    all_points = []
    
    # Collecter les points de toutes les régions
    for region in ['face_contour', 'left_eye', 'right_eye', 'lips_outer']:
        if region in landmarks:
            all_points.extend(landmarks[region])
    
    if not all_points:
        return 0, 0, 1, 1
    
    points = np.array(all_points)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    
    # Ajouter du padding
    x_min = max(0, int(x_min) - padding)
    y_min = max(0, int(y_min) - padding)
    x_max = int(x_max) + padding
    y_max = int(y_max) + padding
    
    return x_min, y_min, x_max - x_min, y_max - y_min

def apply_gaussian_blur_selective(image: np.ndarray, mask: np.ndarray, 
                                 kernel_size: int = 15) -> np.ndarray:
    """
    Applique un flou gaussien uniquement sur la zone du masque
    
    Args:
        image: Image source
        mask: Masque définissant la zone à flouter
        kernel_size: Taille du noyau gaussien
        
    Returns:
        Image avec flou sélectif
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Flouter l'image complète
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    # Créer un masque normalisé
    mask_normalized = mask.astype(np.float32) / 255.0
    mask_3d = np.stack([mask_normalized] * 3, axis=2)
    
    # Mélanger l'original et le flou selon le masque
    result = (blurred * mask_3d + image * (1 - mask_3d)).astype(np.uint8)
    
    return result