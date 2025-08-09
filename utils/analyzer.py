
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path

class MedicalAIAnalyzer:
    """Medical AI Analysis System with CheXNet and M-TRUST"""
    
    def __init__(self, model_path, config_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.load_models(model_path, config_path)
        self.setup_transform()
        
    def load_models(self, model_path, config_path):
        # Load CheXNet
        checkpoint = torch.load(model_path, map_location=self.device)
        self.disease_labels = checkpoint['disease_labels']
        
        # Build model
        self.model = models.densenet121(pretrained=False)
        num_ftrs = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 14),
            nn.Sigmoid()
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
    def setup_transform(self):
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def predict(self, image):
        """Predict diseases from image"""
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            probs = output.squeeze().cpu().numpy()
            
        results = {disease: float(prob) for disease, prob in zip(self.disease_labels, probs)}
        return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
