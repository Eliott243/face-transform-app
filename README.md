# Face Feminization

This project provides tools for face feminization using computer vision techniques.

## Features

- Landmark detection with MediaPipe
- Eye enhancement (enlargement, brow softening)
- Lip modification (enlargement, recoloring, gloss)
- Hair styling (synthetic or template-based)
- Makeup application (foundation, blush, eyeshadow, eyeliner, mascara)
- Image merging with seamless blending
- Utility functions for image processing

## Installation

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the application:
   ```
   cd face_feminization
   python main.py input.jpg output.jpg
   ```
   Or from the parent directory:
   ```
   python face_feminization/main.py input.jpg output.jpg
   ```

## Usage

### Web App (Gradio)
```bash
python app_gradio.py
```

By default, the web app now requires login with:
- Username: `admin`
- Password: `change-me`

You can override credentials with environment variables:
```bash
# Single user
set GRADIO_USERNAME=myuser
set GRADIO_PASSWORD=mypassword

# Or multiple users (comma-separated)
set GRADIO_AUTH_USERS=user1:pass1,user2:pass2
```

### Basic Usage
```bash
python main.py input_image.jpg output_image.jpg
```

### Advanced Options
```bash
# Adjust intensity (0.0-1.0)
python main.py input.jpg output.jpg --intensity 0.8

# Skip certain transformations
python main.py input.jpg output.jpg --skip-hair --skip-makeup

# Use hair template
python main.py input.jpg output.jpg --hair-template template.jpg

# Individual transformations
python main.py input.jpg output_eyes.jpg --only-eyes
python main.py input.jpg output_lips.jpg --only-lips
python main.py input.jpg output_hair.jpg --only-hair
python main.py input.jpg output_makeup.jpg --only-makeup

# Batch processing
python main.py "*.jpg" output_dir --batch

# Debug mode (saves intermediate images)
python main.py input.jpg output.jpg --debug
```

## Command Line Options

- `input`: Input image path or glob pattern for batch processing
- `output`: Output image path or directory for batch processing
- `--intensity`: Transformation intensity (0.0-1.0, default: 0.7)
- `--skip-hair`: Skip hair addition
- `--skip-makeup`: Skip makeup application
- `--hair-template`: Path to hair template image
- `--debug`: Save intermediate images for debugging
- `--batch`: Enable batch processing
- `--only-eyes`: Transform only eyes
- `--only-lips`: Transform only lips
- `--only-hair`: Add only hair
- `--only-makeup`: Apply only makeup

## Modules

- `landmarks.py`: Facial landmark detection using MediaPipe
- `eyes.py`: Eye-related modifications (enlargement, brow softening)
- `lips.py`: Lip enhancements (enlargement, recoloring, gloss)
- `hair.py`: Hair styling features (synthetic or template-based)
- `makeup.py`: Makeup application (foundation, blush, eyeshadow, eyeliner, mascara)
- `merge.py`: Image merging utilities with seamless blending
- `utils.py`: Helper functions for image processing

## Technical Details

- Uses MediaPipe for accurate facial landmark detection
- Implements advanced image processing techniques (morphing, color matching, blending)
- Supports both individual feature modification and full face feminization
- Optimized for real-time processing with configurable intensity levels
- Includes comprehensive error handling and validation

## Author

Assistant IA spécialisé en vision par ordinateur et traitement d'images
