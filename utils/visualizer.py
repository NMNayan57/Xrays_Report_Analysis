# utils/visualizer.py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import io
import base64

class MedicalVisualizer:
    """Visualization utilities for medical AI analysis"""
    
    @staticmethod
    def create_disease_chart(predictions, top_n=7):
        """Create disease probability bar chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get top diseases
        diseases = list(predictions.keys())[:top_n]
        probs = list(predictions.values())[:top_n]
        
        # Color based on probability
        colors = ['red' if p > 0.15 else 'orange' if p > 0.08 else 'green' for p in probs]
        
        # Create bars
        bars = ax.barh(diseases, probs, color=colors)
        ax.set_xlabel('Probability (%)')
        ax.set_title('Disease Detection Results', fontweight='bold')
        ax.set_xlim([0, max(0.3, max(probs) * 1.2)])
        
        # Add percentage labels
        for bar, prob in zip(bars, probs):
            ax.text(prob + 0.005, bar.get_y() + bar.get_height()/2, 
                   f'{prob:.1%}', va='center')
        
        # Add threshold lines
        ax.axvline(x=0.08, color='orange', linestyle='--', alpha=0.3, label='Borderline')
        ax.axvline(x=0.15, color='red', linestyle='--', alpha=0.3, label='Significant')
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def create_bias_comparison(original_length, enhanced_length):
        """Create bias mitigation visualization"""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        categories = ['Original\nReport', 'Enhanced\nReport', 'Improvement']
        values = [original_length, enhanced_length, enhanced_length - original_length]
        colors = ['lightblue', 'lightgreen', 'orange']
        
        bars = ax.bar(categories, values, color=colors)
        ax.set_ylabel('Report Length (characters)')
        ax.set_title('M-TRUST Bias Mitigation', fontweight='bold')
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                   f'{val}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def create_heatmap_overlay(image, predictions):
        """Create simple attention heatmap (simulated for demo)"""
        # This is a simplified version - real Grad-CAM would require more setup
        img_array = np.array(image.convert('RGB'))
        
        # Create simple gradient based on top disease location
        # In real implementation, this would use Grad-CAM
        h, w = img_array.shape[:2]
        
        # Simulate attention map (center-focused for demo)
        y, x = np.ogrid[:h, :w]
        cx, cy = w//2, h//2
        mask = np.exp(-((x-cx)**2 + (y-cy)**2) / (2*(min(w,h)/4)**2))
        
        # Apply colormap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        ax1.imshow(img_array, cmap='gray')
        ax1.set_title('Original X-ray')
        ax1.axis('off')
        
        ax2.imshow(img_array, cmap='gray')
        im = ax2.imshow(mask, cmap='jet', alpha=0.3)
        ax2.set_title('AI Attention Areas (Simulated)')
        ax2.axis('off')
        
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def fig_to_base64(fig):
        """Convert matplotlib figure to base64 for web display"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode()
        plt.close(fig)
        return img_base64