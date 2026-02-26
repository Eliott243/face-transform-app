"""
Interface web Gradio pour le transformateur facial
"""

import gradio as gr
import cv2
import numpy as np
import os
import sys
from datetime import datetime

# Ajouter le chemin des modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'modules'))

try:
    from modules.landmarks import detect_landmarks
    from modules.eyes import feminize_eyes
    from modules.lips import feminize_lips
    from modules.makeup import apply_makeup
    from modules.hair import apply_female_hair
    from modules.merge import merge_transformations
    from modules.utils import resize_image
    
    print("✅ Modules chargés avec succès!")
    
except ImportError as e:
    print(f"❌ Erreur d'importation: {e}")
    sys.exit(1)

def get_auth_credentials():
    auth_users = os.getenv("GRADIO_AUTH_USERS", "").strip()
    if auth_users:
        credentials = []
        for pair in auth_users.split(","):
            item = pair.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError("GRADIO_AUTH_USERS doit être au format user:password,user2:password2")
            username, password = item.split(":", 1)
            username = username.strip()
            password = password.strip()
            if not username or not password:
                raise ValueError("Chaque entrée de GRADIO_AUTH_USERS doit contenir un user et un password")
            credentials.append((username, password))
        if credentials:
            return credentials

    username = os.getenv("GRADIO_USERNAME", "").strip()
    password = os.getenv("GRADIO_PASSWORD", "").strip()

    if username or password:
        if not username or not password:
            raise ValueError("GRADIO_USERNAME et GRADIO_PASSWORD doivent être définis ensemble")
        return [(username, password)]

    default_username = "admin"
    default_password = "change-me"
    print("⚠️ Aucun identifiant fourni, utilisation des credentials par défaut: admin / change-me")
    return [(default_username, default_password)]

def process_image(image, eye_intensity, lip_intensity, makeup_intensity, 
                  add_hair, hair_intensity, overall_intensity):
    """
    Traite une image avec les paramètres donnés
    """
    if image is None:
        return None
    
    # Convertir depuis Gradio (RGB) vers OpenCV (BGR)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Redimensionner si trop grande
    image_bgr = resize_image(image_bgr, max_dim=1024)
    
    try:
        # Détecter les landmarks
        landmarks = detect_landmarks(image_bgr)
        
        if not landmarks:
            return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), "❌ Aucun visage détecté"
        
        result = image_bgr.copy()
        transformations = []
        
        # Appliquer les transformations selon les paramètres
        if eye_intensity > 0.1:
            result = feminize_eyes(result, landmarks, eye_intensity * overall_intensity)
            transformations.append(result.copy())
        
        if lip_intensity > 0.1:
            result = feminize_lips(result, landmarks, lip_intensity * overall_intensity)
            transformations.append(result.copy())
        
        if makeup_intensity > 0.1:
            result = apply_makeup(result, landmarks, makeup_intensity * overall_intensity)
            transformations.append(result.copy())
        
        if add_hair and hair_intensity > 0.1:
            result = apply_female_hair(result, landmarks, None, hair_intensity * overall_intensity)
            transformations.append(result.copy())
        
        # Fusionner si plusieurs transformations
        if len(transformations) > 1:
            result = merge_transformations(image_bgr, transformations, landmarks)
        elif len(transformations) == 1:
            result = transformations[0]
        
        # Convertir de BGR vers RGB pour Gradio
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        
        # Créer une comparaison côte à côte
        comparison = create_comparison(image, result_rgb)
        
        return result_rgb, comparison, "✅ Transformation réussie!"
        
    except Exception as e:
        error_msg = f"❌ Erreur: {str(e)}"
        print(error_msg)
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), None, error_msg

def create_comparison(original, transformed):
    """Crée une image de comparaison côte à côte"""
    if original is None or transformed is None:
        return None
    
    h1, w1 = original.shape[:2]
    h2, w2 = transformed.shape[:2]
    
    # Ajuster à la même hauteur
    max_height = max(h1, h2)
    
    if h1 != max_height:
        scale = max_height / h1
        new_w = int(w1 * scale)
        original = cv2.resize(original, (new_w, max_height))
    
    if h2 != max_height:
        scale = max_height / h2
        new_w = int(w2 * scale)
        transformed = cv2.resize(transformed, (new_w, max_height))
    
    # Combiner
    comparison = np.hstack([original, transformed])
    
    # Ajouter des labels
    h, w = comparison.shape[:2]
    cv2.putText(comparison, "AVANT", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(comparison, "APRES", (w//2 + 20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    # Ligne de séparation
    cv2.line(comparison, (w//2, 0), (w//2, h), (255, 255, 255), 2)
    
    return comparison

def save_result(image, original_image=None):
    """Sauvegarde le résultat"""
    if image is None:
        return "❌ Aucune image à sauvegarder"
    
    # Créer un nom de fichier unique
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"resultat_{timestamp}.jpg"
    
    # Convertir de RGB à BGR pour OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Sauvegarder
    cv2.imwrite(filename, image_bgr)
    
    # Sauvegarder aussi la comparaison si disponible
    if original_image is not None:
        comparison = create_comparison(original_image, image)
        if comparison is not None:
            cv2.imwrite(f"comparaison_{timestamp}.jpg", 
                       cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
    
    return f"✅ Résultat sauvegardé: {filename}"

# Créer l'interface Gradio
with gr.Blocks(title="Transformateur Facial Masculin → Féminin", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Transformateur Facial Masculin → Féminin")
    gr.Markdown("Transformez un visage masculin en visage féminin avec l'IA")
    
    with gr.Row():
        with gr.Column(scale=1):
            # Upload d'image
            input_image = gr.Image(label="📸 Télécharger une photo", type="numpy")
            
            # Contrôles d'intensité
            gr.Markdown("### ⚙️ Paramètres de transformation")
            
            overall_intensity = gr.Slider(0, 1, 0.7, label="Intensité globale", 
                                         info="Contrôle l'effet global")
            
            with gr.Accordion("🔍 Paramètres avancés", open=False):
                eye_intensity = gr.Slider(0, 1, 0.8, label="Intensité yeux", 
                                         info="Agrandissement et éclaircissement des yeux")
                
                lip_intensity = gr.Slider(0, 1, 0.7, label="Intensité lèvres", 
                                         info="Agrandissement et recoloriage des lèvres")
                
                makeup_intensity = gr.Slider(0, 1, 0.6, label="Intensité maquillage", 
                                           info="Fond de teint, blush, etc.")
                
                with gr.Row():
                    add_hair = gr.Checkbox(True, label="Ajouter des cheveux")
                    hair_intensity = gr.Slider(0, 1, 0.5, label="Intensité cheveux", 
                                              visible=True)
                
                # Mettre à jour la visibilité
                add_hair.change(
                    fn=lambda x: gr.Slider(visible=x),
                    inputs=add_hair,
                    outputs=hair_intensity
                )
            
            # Boutons d'action
            with gr.Row():
                process_btn = gr.Button("🚀 Transformer", variant="primary")
                reset_btn = gr.Button("🔄 Réinitialiser")
            
            # Message de statut
            status = gr.Textbox(label="Statut", interactive=False)
        
        with gr.Column(scale=2):
            # Résultats
            gr.Markdown("### 📊 Résultats")
            
            with gr.Tabs():
                with gr.TabItem("🎨 Résultat final"):
                    output_image = gr.Image(label="Image transformée", type="numpy")
                
                with gr.TabItem("📊 Comparaison"):
                    comparison_image = gr.Image(label="Avant/Après", type="numpy")
            
            # Bouton de sauvegarde
            save_btn = gr.Button("💾 Sauvegarder le résultat")
            save_status = gr.Textbox(label="Sauvegarde", interactive=False)
    
    # Gestion des événements
    process_btn.click(
        fn=process_image,
        inputs=[input_image, eye_intensity, lip_intensity, makeup_intensity, 
                add_hair, hair_intensity, overall_intensity],
        outputs=[output_image, comparison_image, status]
    )
    
    reset_btn.click(
        fn=lambda: [None, None, None, 0.7, 0.8, 0.7, 0.6, True, 0.5, "", ""],
        outputs=[input_image, output_image, comparison_image, overall_intensity,
                eye_intensity, lip_intensity, makeup_intensity, add_hair, 
                hair_intensity, status, save_status]
    )
    
    save_btn.click(
        fn=save_result,
        inputs=[output_image, input_image],
        outputs=save_status
    )
    
    # Exemples
    gr.Markdown("### 📸 Exemples")
    gr.Examples(
        examples=[
            ["examples/man1.jpg", 0.7, 0.8, 0.7, 0.6, True, 0.5, 0.7],
            ["examples/man2.jpg", 0.6, 0.7, 0.5, 0.4, True, 0.4, 0.6],
        ],
        inputs=[input_image, eye_intensity, lip_intensity, makeup_intensity, 
                add_hair, hair_intensity, overall_intensity],
        outputs=[output_image, comparison_image, status],
        fn=process_image,
        cache_examples=False
    )
    
    # Informations
    gr.Markdown("""
    ### ℹ️ Instructions
    1. Téléchargez une photo frontale d'un visage masculin
    2. Ajustez les paramètres selon vos préférences
    3. Cliquez sur "Transformer" pour appliquer les modifications
    4. Utilisez "Sauvegarder" pour garder le résultat
    
    ### ⚠️ Notes
    - Pour de meilleurs résultats, utilisez des photos frontales bien éclairées
    - L'application fonctionne mieux avec un seul visage par image
    - Les transformations sont subtiles pour un effet naturel
    """)

if __name__ == "__main__":
    # Créer le dossier examples s'il n'existe pas
    os.makedirs("examples", exist_ok=True)

    auth_credentials = get_auth_credentials()
    
    # Lancer l'application
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        auth=auth_credentials,
        share=False,  # Mettre à True pour un lien public
        debug=True
    )