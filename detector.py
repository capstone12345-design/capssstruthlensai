import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

MODEL_ID = "Imagers/Imager-1-tiny"
MODEL_FILE = "model_imager-1-tiny.safetensors"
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


@st.cache_resource(show_spinner="Loading the lightweight AI detector...")
def load_detector():
    # Keep the model on CPU to avoid downloading GPU/CUDA packages.
    torch.set_num_threads(1)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)

    weights_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename=MODEL_FILE
    )

    state = load_file(weights_path, device="cpu")

    # Support either direct ResNet keys or keys prefixed with "backbone.".
    if state and all(key.startswith("backbone.") for key in state):
        state = {
            key.replace("backbone.", "", 1): value
            for key, value in state.items()
        }

    model.load_state_dict(state)
    model.eval()
    return model


def detect_image(image):
    image = image.convert("RGB")

    # Resize very large uploads before processing to keep memory use modest.
    image.thumbnail((1600, 1600))

    model = load_detector()
    input_tensor = IMAGE_TRANSFORM(image).unsqueeze(0)

    with torch.inference_mode():
        probability = torch.sigmoid(model(input_tensor)).item()

    if probability > THRESHOLD:
        label = "Likely AI-generated"
        confidence = probability
    else:
        label = "Likely real"
        confidence = 1.0 - probability

    return {
        "label": label,
        "confidence": max(0.0, min(1.0, confidence)),
        "ai_probability": max(0.0, min(1.0, probability))
    }
