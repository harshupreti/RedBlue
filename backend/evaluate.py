import matplotlib.pyplot as plt
import os
import torch
from backend.attacks import load_model, load_dataset, fgsm_attack

REPORT_DIR = "./reports"
os.makedirs(REPORT_DIR, exist_ok=True)

def save_adv_image(original, adversarial, filename="adv_sample.png"):
    fig, axs = plt.subplots(1, 2, figsize=(4, 2))
    axs[0].imshow(original.squeeze(), cmap="gray")
    axs[0].set_title("Original")
    axs[0].axis("off")
    axs[1].imshow(adversarial.squeeze(), cmap="gray")
    axs[1].set_title("Adversarial")
    axs[1].axis("off")
    plt.tight_layout()
    path = os.path.join(REPORT_DIR, filename)
    plt.savefig(path)
    plt.close()
    return path

def evaluate_model(model_path=None, epsilon=0.2):
    model = load_model(model_path)
    test_loader = load_dataset()
    
    # Evaluate clean accuracy
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(torch.device("cuda" if torch.cuda.is_available() else "cpu")), labels.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    clean_acc = correct / total
    
    # Run FGSM attack
    adv_acc, adv_images = fgsm_attack(model, test_loader, epsilon)
    
    # Save sample adversarial image
    adv_image_path = save_adv_image(adv_images[0][0], adv_images[0][1])
    
    return clean_acc, adv_acc, adv_image_path
