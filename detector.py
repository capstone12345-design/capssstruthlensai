import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from huggingface_hub import hf_hub_download

MODEL_ID = "Imagers/Imager-1-tiny"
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


def create_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 2)
    )
    return model


@st.cache_resource(show_spinner="Loading AI image detector...")
def load_detector():
    torch.set_num_threads(1)

    model = create_model()
    weights_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="model/model_imager-1-tiny.pth"
    )

    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )
    print("CHECKPOINT CLASS MAPPING:", checkpoint.get("class_mapping"))
    print("CHECKPOINT BEST THRESHOLD:", checkpoint.get("best_threshold"))

    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model


def detect_image(image):
    image = image.convert("RGB")
    model = load_detector()
    input_tensor = IMAGE_TRANSFORM(image).unsqueeze(0)

    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        print("RAW OUTPUT:", output)
        print("SOFTMAX:", probabilities)
    ai_probability = probabilities[0].item()
    real_probability = probabilities[1].item()
    if ai_probability > THRESHOLD:
        label = "Likely AI-generated"
        confidence = ai_probability
    else:
        label = "Likely real"
        confidence = real_probability

    return {
        "label": label,
        "confidence": confidence,
        "ai_probability": ai_probability,
        "real_probability": real_probability,
    }
