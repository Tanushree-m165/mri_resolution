
import os
import sys
import uuid
import cv2
import torch
import numpy as np

from flask import Flask, render_template, request
from models.proposed_model import ProposedSR

# ---------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(ROOT, "static", "uploads")
RESULT_FOLDER = os.path.join(ROOT, "static", "results")

CHECKPOINT = os.path.join(
    ROOT, "checkpoints", "mri_model_improved.pth"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ---------------------------------------
# LOAD IMPROVED TRAINED MODEL
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)
print("Loading improved MRI model...")

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}"
    )

model = ProposedSR(
    scale=4,
    channels=32
).to(device)

model.load_state_dict(
    torch.load(CHECKPOINT, map_location=device)
)

model.eval()

print("Improved MRI model loaded successfully!")


# ---------------------------------------
# IMAGE CLARITY ENHANCEMENT
# ---------------------------------------

def enhance_image(image):

    # Convert to 8-bit grayscale
    image = np.clip(
        image * 255, 0, 255
    ).astype(np.uint8)

    base = image.astype(np.float32)

    # Step 1: Gentle noise reduction
    denoised = cv2.bilateralFilter(
        image, 5, 20, 20
    ).astype(np.float32)

    # Step 2: Improve local contrast
    clahe = cv2.createCLAHE(
        clipLimit=1.3,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(
        denoised.astype(np.uint8)
    ).astype(np.float32)

    # Step 3: Fine detail enhancement
    blur = cv2.GaussianBlur(
        contrast,
        (0, 0),
        0.8
    )

    detail = contrast - blur

    sharpened = contrast + 1.2 * detail

    # Step 4: Controlled edge enhancement
    gx = cv2.Sobel(
        contrast,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        contrast,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    edges = cv2.magnitude(gx, gy)

    edge_mask = np.clip(
        edges / 100.0,
        0,
        1
    )

    final = (
        sharpened
        + 0.12 * edges * edge_mask
    )

    return np.clip(
        final,
        0,
        255
    ).astype(np.uint8)


# ---------------------------------------
# MAIN FLASK ROUTE
# ---------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        file = request.files.get("mri_image")

        if not file or file.filename == "":
            error = "Please select an MRI image."

            return render_template(
                "index.html",
                error=error
            )

        # Generate unique filename
        filename = str(uuid.uuid4()) + ".png"

        upload_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(upload_path)

        # Read uploaded MRI image
        image = cv2.imread(
            upload_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            error = "Invalid image. Upload PNG or JPG."

            return render_template(
                "index.html",
                error=error
            )

        # --------------------------------
        # PREPROCESSING
        # --------------------------------

        image = cv2.resize(
            image,
            (256, 256)
        )

        image = image.astype(
            np.float32
        ) / 255.0

        # Create 4x low-resolution input
        low_res = cv2.resize(
            image,
            (64, 64),
            interpolation=cv2.INTER_CUBIC
        )

        # --------------------------------
        # BICUBIC INTERPOLATION
        # --------------------------------

        bicubic = cv2.resize(
            low_res,
            (256, 256),
            interpolation=cv2.INTER_CUBIC
        )

        # --------------------------------
        # IMPROVED MODEL PREDICTION
        # --------------------------------

        input_tensor = (
            torch.from_numpy(low_res)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            output = model(input_tensor)

        model_output = (
            output.squeeze()
            .cpu()
            .numpy()
        )

        model_output = np.clip(
            model_output,
            0,
            1
        )

        # --------------------------------
        # FINAL CLARITY ENHANCEMENT
        # --------------------------------

        enhanced = enhance_image(model_output)

        # --------------------------------
        # PREPARE DISPLAY IMAGES
        # --------------------------------

        low_display = cv2.resize(
            low_res,
            (256, 256),
            interpolation=cv2.INTER_NEAREST
        )

        low_display = (
            low_display * 255
        ).astype(np.uint8)

        bicubic = (
            np.clip(bicubic, 0, 1) * 255
        ).astype(np.uint8)

        model_display = (
            model_output * 255
        ).astype(np.uint8)

        # --------------------------------
        # SAVE ALL FOUR OUTPUTS
        # --------------------------------

        cv2.imwrite(
            os.path.join(
                RESULT_FOLDER,
                "input_" + filename
            ),
            low_display
        )

        cv2.imwrite(
            os.path.join(
                RESULT_FOLDER,
                "bicubic_" + filename
            ),
            bicubic
        )

        cv2.imwrite(
            os.path.join(
                RESULT_FOLDER,
                "proposed_" + filename
            ),
            model_display
        )

        cv2.imwrite(
            os.path.join(
                RESULT_FOLDER,
                "enhanced_" + filename
            ),
            enhanced
        )

        # --------------------------------
        # SEND RESULTS TO HTML
        # --------------------------------

        result = {
            "original": "results/input_" + filename,
            "bicubic": "results/bicubic_" + filename,
            "enhanced": "results/proposed_" + filename,
            "final": "results/enhanced_" + filename
        }

    return render_template(
        "index.html",
        result=result,
        error=error
    )


# ---------------------------------------
# RUN FLASK APPLICATION
# ---------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
