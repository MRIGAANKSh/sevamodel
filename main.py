import utils.session
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load model
model = YOLO("best.pt", task="classify")

def classify_image(image_path):
    image = Image.open(image_path).convert("RGB")

    results = model(image)
    preds = results[0].probs.data.cpu().numpy()

    # Get class names from the model itself → CORRECT ORDER
    class_names = model.names

    pred_dict = {class_names[i]: float(preds[i]) for i in range(len(class_names))}

    top_idx = preds.argmax()
    top_class = class_names[top_idx]
    top_prob = float(preds[top_idx])

    print("Class probabilities:", pred_dict)
    print("Predicted class:", top_class, "with probability:", top_prob)


if __name__ == "__main__":
    classify_image("4.jpg")
