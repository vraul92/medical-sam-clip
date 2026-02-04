"""
Medical SAM-CLIP: Interactive Web Application
Launch with: python app.py
Opens at: http://localhost:7860

Author: Rahul Vuppalapati
GitHub: https://github.com/vraul92
"""

import gradio as gr
import numpy as np
from PIL import Image
import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from sam_clip import MedicalSAMCLIP, MedicalImagePreprocessor
from visualizer import MedicalVisualizer, MetricsDashboard
from evaluator import SegmentationMetrics

# Global model instance (loaded once)
MODEL = None
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model():
    """Load SAM and CLIP models."""
    global MODEL
    
    if MODEL is not None:
        return MODEL
    
    print("🔄 Loading models...")
    
    # Load SAM
    from segment_anything import sam_model_registry, SamPredictor
    
    # Download checkpoint if needed
    sam_checkpoint = "checkpoints/sam_vit_h_4b8939.pth"
    if not os.path.exists(sam_checkpoint):
        os.makedirs("checkpoints", exist_ok=True)
        print("📥 Downloading SAM checkpoint...")
        import urllib.request
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        urllib.request.urlretrieve(url, sam_checkpoint)
    
    sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
    sam.to(device=DEVICE)
    sam_predictor = SamPredictor(sam)
    
    # Load CLIP
    import clip
    clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
    
    # Create fusion model
    MODEL = MedicalSAMCLIP(sam_predictor, clip_model, device=DEVICE)
    
    print(f"✅ Models loaded on {DEVICE}")
    return MODEL


def segment_medical_image(image, text_prompt, enhance_contrast):
    """
    Main segmentation function for Gradio interface.
    
    Args:
        image: Input PIL Image or numpy array
        text_prompt: Natural language description
        enhance_contrast: Whether to apply CLAHE enhancement
        
    Returns:
        Tuple of (original, mask, overlay, metrics_str, attention_viz)
    """
    try:
        # Load model
        model = load_model()
        
        # Convert to numpy
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        # Ensure RGB
        if len(image_np.shape) == 2:
            image_np = np.stack([image_np] * 3, axis=-1)
        elif image_np.shape[-1] == 4:
            image_np = image_np[:, :, :3]
        
        # Preprocess
        preprocessor = MedicalImagePreprocessor()
        if enhance_contrast:
            image_np = preprocessor.enhance_contrast(image_np)
        
        # Resize for efficiency
        image_resized = preprocessor.resize_for_sam(image_np, target_size=1024)
        
        # Run segmentation
        print(f"🔍 Segmenting: '{text_prompt}'")
        results = model.predict(
            image_resized,
            text_prompt,
            multimask_output=True
        )
        
        mask = results['masks'][0]
        attention = results.get('prompt_attention')
        
        # Resize mask back to original size
        mask_resized = np.array(Image.fromarray(mask.astype(np.uint8)).resize(
            (image_np.shape[1], image_np.shape[0]),
            Image.NEAREST
        )).astype(bool)
        
        # Create overlay
        visualizer = MedicalVisualizer()
        overlay = visualizer._create_overlay(image_np, mask_resized)
        
        # Format metrics (simulated for demo - in real use, compare with GT)
        metrics_text = f"""
**Segmentation Results for:** \"{text_prompt}\"

- **Mask Coverage:** {mask_resized.sum() / mask_resized.size * 100:.1f}% of image
- **Confidence Score:** {results['scores'][0]:.3f}
- **Device:** {DEVICE.upper()}

*Note: Ground truth metrics require labeled dataset for evaluation*
        """.strip()
        
        # Create attention visualization
        if attention is not None:
            attention_img = (attention * 255).astype(np.uint8)
            attention_colored = np.stack([attention_img] * 3, axis=-1)
        else:
            attention_colored = np.zeros_like(image_np)
        
        return (
            image_np,
            mask_resized.astype(np.uint8) * 255,
            overlay,
            metrics_text,
            attention_colored
        )
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None, f"Error: {str(e)}", None


def compare_segmentations(image, prompt1, prompt2):
    """Compare two different text prompts on same image."""
    results = []
    
    for prompt in [prompt1, prompt2]:
        if prompt.strip():
            _, mask, overlay, _, _ = segment_medical_image(image, prompt, False)
            results.append((prompt, mask, overlay))
    
    return results


# Gradio Interface
with gr.Blocks(title="Medical SAM-CLIP: Zero-Shot Segmentation", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🏥 Medical SAM-CLIP
    ### Zero-Shot Medical Image Segmentation with Natural Language
    
    Upload a medical image and describe what to segment. No training required!
    """)
    
    with gr.Tab("🎯 Single Segmentation"):
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="Upload Medical Image",
                    type="pil",
                    sources=["upload", "clipboard"]
                )
                text_prompt = gr.Textbox(
                    label="Describe what to segment",
                    placeholder="e.g., 'segment the left lung' or 'highlight the tumor'",
                    lines=2
                )
                enhance = gr.Checkbox(
                    label="Enhance Contrast (CLAHE)",
                    value=True,
                    info="Recommended for X-rays and low-contrast images"
                )
                segment_btn = gr.Button("🔍 Segment", variant="primary")
                
            with gr.Column(scale=2):
                with gr.Row():
                    output_original = gr.Image(label="Original")
                    output_mask = gr.Image(label="Segmentation Mask")
                with gr.Row():
                    output_overlay = gr.Image(label="Overlay with Contour")
                    output_attention = gr.Image(label="CLIP Attention Map")
                output_metrics = gr.Markdown(label="Results")
    
    with gr.Tab("🔄 Compare Prompts"):
        with gr.Row():
            compare_image = gr.Image(label="Upload Image", type="pil")
        with gr.Row():
            prompt_a = gr.Textbox(label="Prompt A", placeholder="left lung")
            prompt_b = gr.Textbox(label="Prompt B", placeholder="right lung")
        compare_btn = gr.Button("Compare")
        
        with gr.Row():
            result_a_mask = gr.Image(label="Prompt A - Mask")
            result_a_overlay = gr.Image(label="Prompt A - Overlay")
            result_b_mask = gr.Image(label="Prompt B - Mask")
            result_b_overlay = gr.Image(label="Prompt B - Overlay")
    
    with gr.Tab("📚 Examples"):
        gr.Markdown("""
        ### Example Prompts for Different Modalities
        
        **Chest X-ray:**
        - "segment the left lung"
        - "highlight the heart region"
        - "find the ribcage"
        
        **Brain MRI:**
        - "segment the white matter"
        - "highlight the ventricles"
        - "outline the tumor"
        
        **Histopathology:**
        - "segment the cancerous tissue"
        - "highlight the nuclei"
        - "find the stromal region"
        
        **Dermatology:**
        - "segment the lesion"
        - "outline the mole"
        - "highlight irregular borders"
        """)
        
        gr.Examples(
            examples=[
                ["demo_images/chest_xray.jpg", "segment the left lung", True],
                ["demo_images/brain_mri.jpg", "highlight the tumor region", True],
                ["demo_images/skin_lesion.jpg", "segment the lesion", False],
            ],
            inputs=[input_image, text_prompt, enhance],
            label="Try these examples"
        )
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About Medical SAM-CLIP
        
        This tool combines two foundation models for zero-shot medical image segmentation:
        
        - **SAM (Segment Anything Model)** by Meta AI - Generates high-quality segmentation masks
        - **CLIP** by OpenAI - Understands natural language and aligns it with visual features
        
        ### Key Features
        
        ✅ **Zero-Shot**: Works without any training on medical data  
        ✅ **Multi-Modal**: Supports X-ray, CT, MRI, pathology, dermatology  
        ✅ **Natural Language**: Describe what you want in plain English  
        ✅ **Interactive Visualization**: See attention maps and confidence scores  
        
        ### Author
        
        **Rahul Vuppalapati** - Senior Data Scientist  
        [GitHub](https://github.com/vraul92) | [LinkedIn](https://linkedin.com/in/vrc7)
        
        ### Citation
        
        ```bibtex
        @software{vuppalapati2024medsamclip,
          author = {Vuppalapati, Rahul},
          title = {Medical SAM-CLIP: Zero-Shot Medical Image Segmentation},
          year = {2024}
        }
        ```
        """)
    
    # Event handlers
    segment_btn.click(
        fn=segment_medical_image,
        inputs=[input_image, text_prompt, enhance],
        outputs=[output_original, output_mask, output_overlay, output_metrics, output_attention]
    )
    
    compare_btn.click(
        fn=compare_segmentations,
        inputs=[compare_image, prompt_a, prompt_b],
        outputs=[result_a_mask, result_a_overlay, result_b_mask, result_b_overlay]
    )


if __name__ == "__main__":
    print("🚀 Starting Medical SAM-CLIP App...")
    print("📱 Open your browser at: http://localhost:7860")
    print("")
    
    # Launch with auto-open browser
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )
