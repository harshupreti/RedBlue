from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from PIL import Image
import os
from torchvision import datasets, transforms

def generate_pdf_report(clean_acc, adv_acc, adv_image_path, output_file="report.pdf"):
    c = canvas.Canvas(output_file, pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Adversarial Robustness Report")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 100, f"Clean Accuracy: {clean_acc*100:.2f}%")
    c.drawString(50, height - 120, f"Adversarial Accuracy: {adv_acc*100:.2f}%")
    
    # Add image
    c.drawImage(adv_image_path, 50, height - 400, width=200, height=200)
    c.save()
    return output_file


def download_mnist(data_dir="data"):
    """
    Downloads the MNIST dataset into the given directory.
    Returns train and test datasets.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # standard MNIST normalization
    ])
    
    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    
    return train_dataset, test_dataset
