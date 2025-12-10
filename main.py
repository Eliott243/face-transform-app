#!/usr/bin/env python3
"""
Pipeline principal de féminisation faciale
"""

import cv2
import argparse
import sys
import os
import traceback
from glob import glob

# Ajouter le chemin des modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'modules'))

try:
    from modules.landmarks import detect_landmarks
    from modules.eyes import feminize_eyes
    from modules.lips import feminize_lips
    from modules.hair import apply_female_hair
    from modules.makeup import apply_makeup
    from modules.merge import merge_transformations
    from modules.utils import load_image, save_image, resize_image
except ImportError as e:
    print(f"❌ Erreur d'importation: {e}")
    print("Vérifiez que le dossier 'modules' existe et contient les fichiers nécessaires.")
    sys.exit(1)

def setup_logging():
    """Configure le système de logging"""
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('face_feminization.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

def main():
    """Interface CLI"""
    parser = argparse.ArgumentParser(
        description='Pipeline de féminisation faciale - Transforme un visage masculin en féminin',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  python main.py photo.jpg resultat.jpg
  python main.py photo.jpg resultat.jpg --intensity 0.8
  python main.py photo.jpg resultat.jpg --only-eyes
  python main.py photo.jpg resultat.jpg --skip-hair --skip-makeup
  python main.py "photos/*.jpg" dossier_resultat/ --batch
        """
    )
    
    parser.add_argument('input', help='Chemin de l\'image d\'entrée ou pattern glob')
    parser.add_argument('output', help='Chemin de l\'image de sortie ou dossier pour --batch')
    parser.add_argument('--intensity', type=float, default=0.7,
                       help='Intensité de féminisation (0.0-1.0, défaut: 0.7)')
    parser.add_argument('--skip-hair', action='store_true',
                       help='Ne pas ajouter de cheveux')
    parser.add_argument('--skip-makeup', action='store_true',
                       help='Ne pas appliquer de maquillage')
    parser.add_argument('--hair-template', type=str, default=None,
                       help='Chemin vers template de cheveux (PNG avec transparence)')
    parser.add_argument('--debug', action='store_true',
                       help='Sauvegarder les images intermédiaires')
    parser.add_argument('--batch', action='store_true',
                       help='Traitement par lot (input peut être un pattern glob)')
    parser.add_argument('--max-size', type=int, default=1024,
                       help='Taille maximale de l\'image (pixels, défaut: 1024)')
    
    # Options individuelles
    group = parser.add_argument_group('Transformations individuelles')
    group.add_argument('--only-eyes', action='store_true',
                      help='Transformer seulement les yeux')
    group.add_argument('--only-lips', action='store_true',
                      help='Transformer seulement les lèvres')
    group.add_argument('--only-hair', action='store_true',
                      help='Ajouter seulement les cheveux')
    group.add_argument('--only-makeup', action='store_true',
                      help='Appliquer seulement le maquillage')
    
    args = parser.parse_args()
    
    try:
        logger.info(f"Démarrage du pipeline avec les arguments: {args}")
        
        if args.batch:
            # Traitement par lot
            process_batch(args)
        else:
            # Traitement unique
            process_single(args)
            
        logger.info("Pipeline terminé avec succès!")
        
    except Exception as e:
        logger.error(f"Erreur fatale: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)

def process_batch(args):
    """Traitement par lot d'images"""
    input_files = glob(args.input)
    if not input_files:
        logger.error(f"Aucun fichier trouvé avec le pattern: {args.input}")
        return
    
    output_dir = args.output
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Création du dossier de sortie: {output_dir}")
    
    logger.info(f"Traitement de {len(input_files)} images...")
    
    for i, input_path in enumerate(input_files, 1):
        try:
            filename = os.path.basename(input_path)
            output_path = os.path.join(output_dir, f"feminized_{filename}")
            
            logger.info(f"[{i}/{len(input_files)}] Traitement: {filename}")
            
            # Créer une copie des args pour cette image
            single_args = type('Args', (), {
                'input': input_path,
                'output': output_path,
                'intensity': args.intensity,
                'skip_hair': args.skip_hair,
                'skip_makeup': args.skip_makeup,
                'hair_template': args.hair_template,
                'debug': args.debug,
                'max_size': args.max_size,
                'only_eyes': args.only_eyes,
                'only_lips': args.only_lips,
                'only_hair': args.only_hair,
                'only_makeup': args.only_makeup
            })
            
            process_single(single_args)
            
        except Exception as e:
            logger.error(f"Erreur sur {input_path}: {e}")

def process_single(args):
    """Traite une seule image"""
    logger.info(f"Chargement: {args.input}")
    
    # 1. Charger et redimensionner l'image
    image = load_image(args.input)
    image = resize_image(image, args.max_size)
    logger.info(f"Image chargée: {image.shape}")
    
    # 2. Détecter les landmarks
    logger.info("Détection des landmarks...")
    landmarks = detect_landmarks(image)
    if not landmarks:
        logger.error("Aucun visage détecté dans l'image")
        return
    
    logger.info(f"Landmarks détectés: {len(landmarks)} régions")
    
    # 3. Vérifier les options exclusives
    only_modes = ['only_eyes', 'only_lips', 'only_hair', 'only_makeup']
    active_modes = [getattr(args, mode) for mode in only_modes]
    
    if sum(active_modes) > 1:
        raise ValueError("Une seule option --only-* peut être utilisée à la fois")
    
    # 4. Pipeline de transformation
    if args.only_eyes:
        logger.info("Mode: Transformation des yeux seulement")
        final_image = feminize_eyes(image, landmarks, args.intensity)
        
    elif args.only_lips:
        logger.info("Mode: Transformation des lèvres seulement")
        final_image = feminize_lips(image, landmarks, args.intensity)
        
    elif args.only_hair:
        logger.info("Mode: Ajout de cheveux seulement")
        final_image = apply_female_hair(image, landmarks, args.hair_template, args.intensity)
        
    elif args.only_makeup:
        logger.info("Mode: Maquillage seulement")
        final_image = apply_makeup(image, landmarks, args.intensity)
        
    else:
        # Pipeline complet
        logger.info("Mode: Pipeline complet")
        
        transformed_images = []
        step_names = []
        
        # Yeux
        logger.info("Étape 1/4: Transformation des yeux...")
        img_eyes = feminize_eyes(image, landmarks, args.intensity)
        transformed_images.append(img_eyes)
        step_names.append('eyes')
        
        # Lèvres
        logger.info("Étape 2/4: Transformation des lèvres...")
        img_lips = feminize_lips(img_eyes, landmarks, args.intensity)
        transformed_images.append(img_lips)
        step_names.append('lips')
        
        # Cheveux
        current_img = img_lips
        if not args.skip_hair:
            logger.info("Étape 3/4: Ajout de cheveux...")
            current_img = apply_female_hair(current_img, landmarks, args.hair_template, args.intensity)
            transformed_images.append(current_img)
            step_names.append('hair')
        
        # Maquillage
        if not args.skip_makeup:
            logger.info("Étape 4/4: Application du maquillage...")
            current_img = apply_makeup(current_img, landmarks, args.intensity)
            transformed_images.append(current_img)
            step_names.append('makeup')
        
        # Fusion
        logger.info("Fusion des transformations...")
        final_image = merge_transformations(image, transformed_images, landmarks)
    
    # 5. Sauvegarde
    logger.info(f"Sauvegarde: {args.output}")
    save_image(final_image, args.output)
    
    # 6. Débogage (sauvegarde les étapes intermédiaires)
    if args.debug and not any(active_modes):
        save_debug_images(image, transformed_images, step_names, args.output)
    
    logger.info(f"✅ Transformation terminée: {args.output}")

def save_debug_images(original, transformed_list, step_names, output_path):
    """Sauvegarde les images intermédiaires pour débogage"""
    base_name = os.path.splitext(output_path)[0]
    
    # Sauvegarder l'original
    original_path = f"{base_name}_original.jpg"
    cv2.imwrite(original_path, original)
    logger.debug(f"  Débug: {original_path}")
    
    # Sauvegarder chaque étape
    for name, img in zip(step_names, transformed_list):
        debug_path = f"{base_name}_{name}.jpg"
        cv2.imwrite(debug_path, img)
        logger.debug(f"  Débug: {debug_path}")
    
    # Sauvegarder un comparatif côte à côte
    if transformed_list:
        final = transformed_list[-1]
        comparison = create_comparison_image(original, final)
        comparison_path = f"{base_name}_comparison.jpg"
        cv2.imwrite(comparison_path, comparison)
        logger.debug(f"  Débug: {comparison_path}")

def create_comparison_image(before, after):
    """Crée une image de comparaison côte à côte"""
    h_before, w_before = before.shape[:2]
    h_after, w_after = after.shape[:2]
    
    # S'assurer qu'elles ont la même hauteur
    max_height = max(h_before, h_after)
    
    # Redimensionner pour avoir la même hauteur
    if h_before != max_height:
        scale = max_height / h_before
        new_w = int(w_before * scale)
        before = cv2.resize(before, (new_w, max_height))
    
    if h_after != max_height:
        scale = max_height / h_after
        new_w = int(w_after * scale)
        after = cv2.resize(after, (new_w, max_height))
    
    # Combiner côte à côte
    comparison = np.hstack([before, after])
    
    # Ajouter des labels
    h, w = comparison.shape[:2]
    cv2.putText(comparison, "AVANT", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "APRES", (w//2 + 10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return comparison

if __name__ == "__main__":
    main()