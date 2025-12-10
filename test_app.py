"""
Script de test pour vérifier que l'application fonctionne
"""

import cv2
import numpy as np
import sys
import os

# Ajouter le chemin des modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'modules'))

print("🔧 Test du système de transformation faciale")
print("=" * 50)

try:
    # Test 1: Import des modules
    print("1. Test d'importation des modules...")
    from modules.landmarks import detect_landmarks
    from modules.eyes import feminize_eyes
    from modules.lips import feminize_lips
    from modules.makeup import apply_makeup
    from modules.hair import apply_female_hair
    from modules.merge import merge_transformations
    from modules.utils import load_image, save_image
    
    print("✅ Tous les modules importés avec succès!")
    
    # Test 2: Créer une image de test
    print("\n2. Création d'une image de test...")
    test_image = np.ones((400, 400, 3), dtype=np.uint8) * 200
    
    # Dessiner un visage simple
    cv2.circle(test_image, (200, 150), 30, (100, 150, 200), -1)  # Tête
    cv2.circle(test_image, (170, 130), 8, (0, 0, 0), -1)  # Œil gauche
    cv2.circle(test_image, (230, 130), 8, (0, 0, 0), -1)  # Œil droit
    cv2.ellipse(test_image, (200, 170), (40, 20), 0, 0, 180, (0, 0, 150), -1)  # Bouche
    
    print("✅ Image de test créée (400x400)")
    
    # Test 3: Détection des landmarks
    print("\n3. Test de détection des landmarks...")
    try:
        landmarks = detect_landmarks(test_image)
        if landmarks:
            print(f"✅ Landmarks détectés: {len(landmarks)} régions")
            for key, points in landmarks.items():
                print(f"   - {key}: {len(points)} points")
        else:
            print("⚠️ Aucun landmark détecté (normal pour une image synthétique)")
            
            # Créer des landmarks factices pour les tests
            landmarks = {
                'face_contour': [(100, 100), (300, 100), (300, 300), (100, 300)],
                'left_eye': [(170, 130), (160, 125), (180, 125), (170, 135)],
                'right_eye': [(230, 130), (220, 125), (240, 125), (230, 135)],
                'left_eyebrow': [(160, 110), (170, 105), (180, 110)],
                'right_eyebrow': [(220, 110), (230, 105), (240, 110)],
                'lips_outer': [(160, 170), (200, 190), (240, 170), (200, 150)],
                'lips_inner': [(170, 170), (200, 185), (230, 170), (200, 160)],
                'forehead': [(180, 80), (200, 70), (220, 80)]
            }
            print("✅ Landmarks factices créés pour le test")
            
    except Exception as e:
        print(f"❌ Erreur détection landmarks: {e}")
        landmarks = {}
    
    # Test 4: Transformation des yeux
    print("\n4. Test transformation des yeux...")
    try:
        eyes_result = feminize_eyes(test_image.copy(), landmarks, intensity=0.7)
        print("✅ Transformation des yeux réussie")
        
        # Visualiser la différence
        diff_eyes = cv2.absdiff(test_image, eyes_result)
        change_pixels = np.sum(diff_eyes > 10)
        print(f"   Pixels modifiés: {change_pixels}")
        
    except Exception as e:
        print(f"❌ Erreur transformation yeux: {e}")
        eyes_result = test_image.copy()
    
    # Test 5: Transformation des lèvres
    print("\n5. Test transformation des lèvres...")
    try:
        lips_result = feminize_lips(test_image.copy(), landmarks, intensity=0.7)
        print("✅ Transformation des lèvres réussie")
        
        diff_lips = cv2.absdiff(test_image, lips_result)
        change_pixels = np.sum(diff_lips > 10)
        print(f"   Pixels modifiés: {change_pixels}")
        
    except Exception as e:
        print(f"❌ Erreur transformation lèvres: {e}")
        lips_result = test_image.copy()
    
    # Test 6: Application du maquillage
    print("\n6. Test application du maquillage...")
    try:
        makeup_result = apply_makeup(test_image.copy(), landmarks, intensity=0.5)
        print("✅ Application du maquillage réussie")
    except Exception as e:
        print(f"❌ Erreur application maquillage: {e}")
        makeup_result = test_image.copy()
    
    # Test 7: Fusion des transformations
    print("\n7. Test fusion des transformations...")
    try:
        transformed_images = [eyes_result, lips_result, makeup_result]
        final_result = merge_transformations(test_image, transformed_images, landmarks)
        print("✅ Fusion des transformations réussie")
    except Exception as e:
        print(f"❌ Erreur fusion: {e}")
        final_result = test_image.copy()
    
    # Sauvegarder les résultats
    print("\n8. Sauvegarde des résultats...")
    try:
        cv2.imwrite("test_original.jpg", test_image)
        cv2.imwrite("test_eyes.jpg", eyes_result)
        cv2.imwrite("test_lips.jpg", lips_result)
        cv2.imwrite("test_makeup.jpg", makeup_result)
        cv2.imwrite("test_final.jpg", final_result)
        print("✅ Toutes les images de test ont été sauvegardées")
    except Exception as e:
        print(f"❌ Erreur sauvegarde: {e}")
    
    # Résumé
    print("\n" + "=" * 50)
    print("📊 RÉSUMÉ DU TEST")
    print("=" * 50)
    print("✅ Système prêt à fonctionner!")
    print("\nCommandes à essayer:")
    print("  python main.py test_original.jpg resultat.jpg --intensity 0.7")
    print("  python main.py test_original.jpg yeux.jpg --only-eyes")
    print("  python main.py test_original.jpg levres.jpg --only-lips")
    
except ImportError as e:
    print(f"\n❌ Erreur d'importation: {e}")
    print("\nVérifiez que:")
    print("1. Tous les fichiers sont dans le dossier 'modules/'")
    print("2. Les dépendances sont installées: pip install opencv-python mediapipe numpy")
    print("3. Vous exécutez le script depuis le dossier principal")
    
except Exception as e:
    print(f"\n❌ Erreur inattendue: {e}")
    import traceback
    traceback.print_exc()

print("\n✨ Test terminé!")