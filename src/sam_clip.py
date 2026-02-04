"""
Medical SAM-CLIP: Core fusion module
Combines Segment Anything Model with CLIP for zero-shot medical segmentation

Author: Rahul Vuppalapati
GitHub: https://github.com/vraul92
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List
import cv2
from PIL import Image


class MedicalSAMCLIP(nn.Module):
    """
    Zero-shot medical image segmentation using SAM + CLIP fusion.
    
    Args:
        sam_model: Pretrained SAM model
        clip_model: Pretrained CLIP model
        device: torch device
    """
    
    def __init__(self, sam_model, clip_model, device='cuda'):
        super().__init__()
        self.device = device
        self.sam = sam_model.to(device)
        self.clip = clip_model.to(device)
        
        # Freeze base models (zero-shot)
        for param in self.sam.parameters():
            param.requires_grad = False
        for param in self.clip.parameters():
            param.requires_grad = False
            
        # Learnable fusion module (lightweight adapter)
        self.fusion = nn.Sequential(
            nn.Linear(512 + 256, 512),  # CLIP + SAM features
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256)
        ).to(device)
        
        # Text-guided attention
        self.text_attention = nn.MultiheadAttention(256, num_heads=8, batch_first=True).to(device)
        
    @torch.no_grad()
    def encode_text(self, text_prompt: str) -> torch.Tensor:
        """Encode text prompt using CLIP."""
        import clip as clip_lib
        text_tokens = clip_lib.tokenize([text_prompt]).to(self.device)
        text_features = self.clip.encode_text(text_tokens)
        text_features = F.normalize(text_features, dim=-1)
        return text_features
    
    @torch.no_grad()
    def encode_image(self, image: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode image using both SAM and CLIP.
        
        Returns:
            sam_features: SAM image embeddings
            clip_features: CLIP visual embeddings
        """
        # SAM encoding
        self.sam.set_image(image)
        sam_features = self.sam.features  # [1, 256, 64, 64]
        
        # CLIP encoding
        clip_input = self._preprocess_for_clip(image)
        clip_features = self.clip.encode_image(clip_input)
        clip_features = F.normalize(clip_features, dim=-1)
        
        return sam_features, clip_features
    
    def _preprocess_for_clip(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for CLIP."""
        import clip as clip_lib
        # Resize to 224x224
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.convert('RGB')
        image = image.resize((224, 224))
        
        # Convert to tensor
        image_array = np.array(image).astype(np.float32) / 255.0
        mean = np.array([0.48145466, 0.4578275, 0.40821073])
        std = np.array([0.26862954, 0.26130258, 0.27577711])
        image_array = (image_array - mean) / std
        
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def generate_prompt_embeddings(self, 
                                   text_features: torch.Tensor,
                                   sam_features: torch.Tensor) -> torch.Tensor:
        """
        Fuse text and visual features for SAM prompting.
        
        Args:
            text_features: [1, 512] CLIP text embedding
            sam_features: [1, 256, H, W] SAM image features
            
        Returns:
            point_embeddings: [N, 256] for SAM prompt encoder
        """
        # Get spatial dimensions
        B, C, H, W = sam_features.shape
        
        # Flatten SAM features
        sam_flat = sam_features.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]
        
        # Expand text features to spatial
        text_expanded = text_features.unsqueeze(1).expand(-1, H * W, -1)  # [B, HW, 512]
        
        # Concatenate and fuse
        combined = torch.cat([text_expanded, sam_flat], dim=-1)  # [B, HW, 768]
        fused = self.fusion(combined)  # [B, HW, 256]
        
        # Apply text-guided attention
        fused_attn, _ = self.text_attention(fused, fused, fused)
        
        # Reshape back
        prompt_embeddings = fused_attn.permute(0, 2, 1).view(B, 256, H, W)
        
        return prompt_embeddings
    
    @torch.no_grad()
    def predict(self, 
                image: np.ndarray,
                text_prompt: str,
                multimask_output: bool = True) -> dict:
        """
        Zero-shot segmentation prediction.
        
        Args:
            image: Input medical image [H, W, 3]
            text_prompt: Natural language description
            multimask_output: Return multiple mask candidates
            
        Returns:
            dict with masks, scores, logits
        """
        # Encode inputs
        text_features = self.encode_text(text_prompt)
        sam_features, clip_features = self.encode_image(image)
        
        # Generate prompt embeddings
        prompt_embeds = self.generate_prompt_embeddings(text_features, sam_features)
        
        # Use prompt embeddings to guide mask generation
        # Convert to point prompts (sampling high-activation regions)
        h, w = image.shape[:2]
        
        # Sample points based on prompt attention
        prompt_flat = prompt_embeds[0].mean(0)  # [H, W]
        prompt_flat = F.interpolate(
            prompt_flat.unsqueeze(0).unsqueeze(0),
            size=(h, w),
            mode='bilinear',
            align_corners=False
        )[0, 0]
        
        # Find high-activation regions
        prompt_np = prompt_flat.cpu().numpy()
        prompt_np = (prompt_np - prompt_np.min()) / (prompt_np.max() - prompt_np.min())
        
        # Threshold to get point prompts
        threshold = 0.7
        y_coords, x_coords = np.where(prompt_np > threshold)
        
        if len(y_coords) == 0:
            # Fallback to center
            point_coords = np.array([[w // 2, h // 2]])
            point_labels = np.array([1])
        else:
            # Sample top K points
            k = min(5, len(y_coords))
            top_indices = np.argsort(prompt_np[y_coords, x_coords])[-k:]
            point_coords = np.stack([x_coords[top_indices], y_coords[top_indices]], axis=1)
            point_labels = np.ones(k)
        
        # Generate masks with SAM
        masks, scores, logits = self.sam.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=multimask_output
        )
        
        # Rerank masks using CLIP similarity
        if multimask_output:
            mask_scores = self._rerank_masks(image, masks, text_features)
            best_idx = np.argmax(mask_scores)
            masks = masks[best_idx:best_idx+1]
            scores = np.array([mask_scores[best_idx]])
        
        return {
            'masks': masks,
            'scores': scores,
            'logits': logits,
            'prompt_attention': prompt_np
        }
    
    def _rerank_masks(self, 
                      image: np.ndarray,
                      masks: np.ndarray,
                      text_features: torch.Tensor) -> np.ndarray:
        """Rerank masks using CLIP similarity."""
        scores = []
        
        for mask in masks:
            # Extract masked region
            masked_image = image.copy()
            masked_image[~mask.astype(bool)] = 0
            
            # Encode with CLIP
            clip_input = self._preprocess_for_clip(masked_image)
            image_features = self.clip.encode_image(clip_input)
            image_features = F.normalize(image_features, dim=-1)
            
            # Compute similarity
            similarity = (text_features @ image_features.T).item()
            scores.append(similarity)
            
        return np.array(scores)


class MedicalImagePreprocessor:
    """Preprocess medical images for SAM-CLIP."""
    
    @staticmethod
    def load_dicom(dicom_path: str) -> np.ndarray:
        """Load and normalize DICOM image."""
        import pydicom
        ds = pydicom.dcmread(dicom_path)
        image = ds.pixel_array.astype(np.float32)
        
        # Normalize to 0-255
        image = (image - image.min()) / (image.max() - image.min()) * 255
        image = image.astype(np.uint8)
        
        # Convert to RGB
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
            
        return image
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, method: str = 'clahe') -> np.ndarray:
        """Apply medical image enhancement."""
        if method == 'clahe':
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return image
    
    @staticmethod
    def resize_for_sam(image: np.ndarray, target_size: int = 1024) -> np.ndarray:
        """Resize image maintaining aspect ratio."""
        h, w = image.shape[:2]
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Pad to square
        result = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2
        result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return result
