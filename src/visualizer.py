"""
Interactive visualizations and dashboards for Medical SAM-CLIP
Author: Rahul Vuppalapati
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Optional
import cv2


class MedicalVisualizer:
    """Interactive visualization for medical segmentation results."""
    
    def __init__(self):
        self.colors = {
            'mask': 'rgba(255, 0, 0, 0.4)',
            'contour': 'rgba(255, 255, 0, 1)',
            'attention': 'Viridis'
        }
    
    def create_segmentation_dashboard(self,
                                      original_image: np.ndarray,
                                      mask: np.ndarray,
                                      attention_map: Optional[np.ndarray] = None,
                                      prompt: str = "") -> go.Figure:
        """
        Create interactive dashboard with original, mask, overlay, and attention.
        
        Args:
            original_image: Input image [H, W, 3]
            mask: Binary segmentation mask [H, W]
            attention_map: CLIP attention visualization [H, W]
            prompt: Text prompt used
            
        Returns:
            plotly Figure with subplots
        """
        # Determine subplot layout
        if attention_map is not None:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Original Image',
                    f'Segmentation: "{prompt}"' if prompt else 'Segmentation',
                    'Mask Overlay',
                    'CLIP Attention Map'
                ),
                vertical_spacing=0.1,
                horizontal_spacing=0.05
            )
        else:
            fig = make_subplots(
                rows=1, cols=3,
                subplot_titles=(
                    'Original Image',
                    'Segmentation Mask',
                    'Overlay'
                ),
                horizontal_spacing=0.05
            )
        
        # Original image
        fig.add_trace(
            go.Image(z=original_image),
            row=1, col=1
        )
        
        # Segmentation mask
        mask_rgba = np.zeros((*mask.shape, 4))
        mask_rgba[mask > 0] = [1, 0, 0, 0.5]  # Red with transparency
        
        fig.add_trace(
            go.Image(z=original_image),
            row=1, col=2 if attention_map else 2
        )
        fig.add_trace(
            go.Image(z=(mask_rgba * 255).astype(np.uint8)),
            row=1, col=2 if attention_map else 2
        )
        
        # Overlay with contour
        overlay = self._create_overlay(original_image, mask)
        fig.add_trace(
            go.Image(z=overlay),
            row=1 if attention_map else 1, 
            col=3 if attention_map else 3
        )
        
        # Attention map
        if attention_map is not None:
            fig.add_trace(
                go.Heatmap(
                    z=attention_map,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title='Attention', x=1.02)
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text=f"Medical SAM-CLIP Segmentation Results",
            title_x=0.5,
            height=800 if attention_map else 500,
            width=1200,
            showlegend=False,
            template='plotly_dark'
        )
        
        # Remove axes
        for i in range(1, 5 if attention_map else 4):
            fig.update_xaxes(showticklabels=False, row=(i-1)//2 + 1 if attention_map else 1, col=(i-1)%2 + 1 if attention_map else i)
            fig.update_yaxes(showticklabels=False, row=(i-1)//2 + 1 if attention_map else 1, col=(i-1)%2 + 1 if attention_map else i)
        
        return fig
    
    def create_metrics_chart(self, 
                            metrics: Dict[str, float],
                            title: str = "Segmentation Metrics") -> go.Figure:
        """
        Create interactive metrics bar chart.
        
        Args:
            metrics: Dict with metric names and values
            title: Chart title
            
        Returns:
            plotly Figure
        """
        metrics_names = list(metrics.keys())
        metrics_values = list(metrics.values())
        
        colors = ['#10b981' if v > 0.8 else '#f59e0b' if v > 0.6 else '#ef4444' 
                  for v in metrics_values]
        
        fig = go.Figure(data=[
            go.Bar(
                x=metrics_names,
                y=metrics_values,
                marker_color=colors,
                text=[f'{v:.3f}' for v in metrics_values],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title='Metric',
            yaxis_title='Score',
            yaxis_range=[0, 1],
            template='plotly_dark',
            height=400,
            width=600
        )
        
        # Add horizontal reference lines
        fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                     annotation_text="Excellent", annotation_position="right")
        fig.add_hline(y=0.6, line_dash="dash", line_color="orange",
                     annotation_text="Good", annotation_position="right")
        
        return fig
    
    def create_comparison_dashboard(self,
                                   images: List[np.ndarray],
                                   masks: List[np.ndarray],
                                   prompts: List[str],
                                   dataset_name: str) -> go.Figure:
        """
        Create comparison dashboard for multiple segmentation examples.
        
        Args:
            images: List of input images
            masks: List of segmentation masks
            prompts: List of text prompts
            dataset_name: Name of dataset
            
        Returns:
            plotly Figure
        """
        n_samples = len(images)
        n_cols = min(3, n_samples)
        n_rows = (n_samples + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, cols=n_cols * 2,
            subplot_titles=[f'{prompts[i][:30]}...' if len(prompts[i]) > 30 else prompts[i] 
                           for i in range(n_samples) for _ in range(2)],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )
        
        for idx, (img, mask, prompt) in enumerate(zip(images, masks, prompts)):
            row = idx // n_cols + 1
            col_base = (idx % n_cols) * 2 + 1
            
            # Original
            fig.add_trace(go.Image(z=img), row=row, col=col_base)
            
            # Segmentation
            overlay = self._create_overlay(img, mask)
            fig.add_trace(go.Image(z=overlay), row=row, col=col_base + 1)
        
        fig.update_layout(
            title_text=f"{dataset_name} - Zero-Shot Segmentation Results",
            height=300 * n_rows,
            width=400 * n_cols * 2,
            showlegend=False,
            template='plotly_dark'
        )
        
        return fig
    
    def create_3d_segmentation_view(self,
                                   volume: np.ndarray,
                                   mask_volume: np.ndarray,
                                   slice_axis: int = 0) -> go.Figure:
        """
        Create 3D interactive view for volumetric medical data.
        
        Args:
            volume: 3D medical volume [D, H, W] or [D, H, W, 3]
            mask_volume: 3D segmentation mask [D, H, W]
            slice_axis: Axis for slicing (0=axial, 1=sagittal, 2=coronal)
            
        Returns:
            plotly Figure with slider
        """
        n_slices = volume.shape[slice_axis]
        
        # Create figure with slider
        fig = go.Figure()
        
        # Add frames for each slice
        frames = []
        for i in range(n_slices):
            if slice_axis == 0:
                slice_img = volume[i]
                slice_mask = mask_volume[i]
            elif slice_axis == 1:
                slice_img = volume[:, i, :]
                slice_mask = mask_volume[:, i, :]
            else:
                slice_img = volume[:, :, i]
                slice_mask = mask_volume[:, :, i]
            
            # Create overlay
            overlay = self._create_overlay(slice_img, slice_mask)
            
            frames.append(go.Frame(
                data=[go.Image(z=overlay)],
                name=str(i)
            ))
        
        fig.frames = frames
        
        # Initial frame
        if slice_axis == 0:
            initial_img = volume[n_slices // 2]
            initial_mask = mask_volume[n_slices // 2]
        elif slice_axis == 1:
            initial_img = volume[:, n_slices // 2, :]
            initial_mask = mask_volume[:, n_slices // 2, :]
        else:
            initial_img = volume[:, :, n_slices // 2]
            initial_mask = mask_volume[:, :, n_slices // 2]
        
        overlay = self._create_overlay(initial_img, initial_mask)
        fig.add_trace(go.Image(z=overlay))
        
        # Add slider
        sliders = [{
            'steps': [
                {
                    'args': [[str(i)], {
                        'frame': {'duration': 0, 'redraw': True},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }],
                    'label': str(i),
                    'method': 'animate'
                }
                for i in range(n_slices)
            ],
            'transition': {'duration': 0},
            'x': 0.1,
            'y': 0,
            'currentvalue': {'visible': True, 'prefix': 'Slice: '},
            'len': 0.9
        }]
        
        fig.update_layout(
            title='3D Volume Segmentation Viewer',
            sliders=sliders,
            height=600,
            width=800,
            template='plotly_dark'
        )
        
        return fig
    
    def _create_overlay(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Create overlay image with mask contour."""
        overlay = image.copy()
        
        # Create colored mask
        mask_colored = np.zeros_like(image)
        mask_colored[mask > 0] = [255, 0, 0]  # Red
        
        # Blend
        alpha = 0.4
        overlay = cv2.addWeighted(overlay, 1, mask_colored, alpha, 0)
        
        # Add contour
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)
        
        return overlay


class MetricsDashboard:
    """Dashboard for tracking and visualizing evaluation metrics."""
    
    @staticmethod
    def create_comparison_table(results: Dict[str, Dict[str, float]]) -> go.Figure:
        """
        Create interactive comparison table across datasets.
        
        Args:
            results: Dict of {dataset_name: {metric: value}}
            
        Returns:
            plotly Figure
        """
        datasets = list(results.keys())
        metrics = list(results[datasets[0]].keys())
        
        # Prepare data
        data = []
        for metric in metrics:
            row = [metric]
            for dataset in datasets:
                value = results[dataset].get(metric, 0)
                row.append(f'{value:.4f}')
            data.append(row)
        
        # Create table
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=['Metric'] + datasets,
                fill_color='#1f2937',
                align='center',
                font=dict(color='white', size=14)
            ),
            cells=dict(
                values=list(zip(*data)),
                fill_color=[['#374151', '#4b5563'] * (len(data) // 2 + 1)][:len(data)],
                align='center',
                font=dict(color='white', size=12),
                height=30
            )
        )])
        
        fig.update_layout(
            title='Zero-Shot Segmentation Performance Comparison',
            height=100 + len(metrics) * 35,
            width=800,
            template='plotly_dark'
        )
        
        return fig
    
    @staticmethod
    def create_radar_chart(results: Dict[str, Dict[str, float]],
                          dataset_name: str) -> go.Figure:
        """
        Create radar chart for multi-metric visualization.
        
        Args:
            results: Dict of {method: {metric: value}}
            dataset_name: Dataset name
            
        Returns:
            plotly Figure
        """
        methods = list(results.keys())
        metrics = list(results[methods[0]].keys())
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Plotly
        
        for i, method in enumerate(methods):
            values = [results[method][m] for m in metrics]
            values += values[:1]  # Close the polygon
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill='toself',
                name=method,
                line_color=colors[i % len(colors)]
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1])
            ),
            showlegend=True,
            title=f'{dataset_name} - Method Comparison',
            template='plotly_dark',
            height=500,
            width=600
        )
        
        return fig
