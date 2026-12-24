import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from huggingface_hub import hf_hub_download


MODEL_ID = "Imagers/Imager-1-tiny"
MODEL_FILE = "model/model_imager-1-tiny.pth"
THRESHOLD = 0.385

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class ImagerTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, image):
        return self.backbone(image)


@st.cache_resource(show_spinner="Loading the AI image detector...")
def load_detector():
    torch.set_num_threads(1)

    weights_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename=MODEL_FILE
    )

    model = ImagerTiny()

    try:
        state = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
   
        state = torch.load(weights_path, map_location="cpu")

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def detect_image(image):
    image = image.convert("RGB")
    image.thumbnail((1600, 1600))

    model = load_detector()
    input_tensor = IMAGE_TRANSFORM(image).unsqueeze(0)

    with torch.inference_mode():
        logit = model(input_tensor)
        ai_probability = torch.sigmoid(logit).item()

    if ai_probability > THRESHOLD:
        label = "Likely AI-generated"
        confidence = ai_probability
    else:
        label = "Likely real"
        confidence = 1.0 - ai_probability

    return {
        "label": label,
        "confidence": max(0.0, min(1.0, confidence)),
        "ai_probability": max(0.0, min(1.0, ai_probability))
    }
