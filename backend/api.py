from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from backend.evaluate import evaluate_model
from backend.utils import generate_pdf_report, download_mnist

# Folder to store uploaded models
UPLOAD_DIR = "./models"
os.makedirs(UPLOAD_DIR, exist_ok=True)

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="Adversarial Robustness Testing Platform")

# Allow CORS (for Streamlit frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload_model/")
async def upload_model(file: UploadFile = File(...)):
    file_location = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_location, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"filename": file.filename, "path": file_location}


# ✅ New dataset loader
@app.post("/load_dataset/")
async def load_dataset(dataset_name: str):
    dataset_path = os.path.join(DATA_DIR, dataset_name)

    if os.path.exists(dataset_path):
        return {"status": "exists", "message": f"{dataset_name} already available at {dataset_path}"}

    if dataset_name.lower() == "mnist":
        download_mnist(DATA_DIR)
        return {"status": "downloaded", "message": f"{dataset_name} dataset downloaded to {DATA_DIR}"}

    return {"status": "error", "message": f"Dataset {dataset_name} not supported yet."}


@app.post("/run_attack/")
async def run_attack(filename: str, epsilon: float = 0.2):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        return {"error": "Model file not found"}
    
    clean_acc, adv_acc, adv_image_path = evaluate_model(file_path, epsilon)

    report_file = generate_pdf_report(clean_acc, adv_acc, adv_image_path)
    return {
        "clean_accuracy": round(clean_acc*100, 2),
        "adversarial_accuracy": round(adv_acc*100, 2),
        "adv_image_path": adv_image_path,
        "report_file": report_file
    }

from fastapi.responses import FileResponse

@app.get("/get_adv_image/")
def get_adv_image():
    return FileResponse("results/adv_example.png")
