import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import foolbox as fb

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset (MNIST for simplicity)
def load_dataset():
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    return test_loader

# Load model (for prototype, pretrained on MNIST)
def load_model(model_path=None):
    model = torchvision.models.resnet18(num_classes=10)  # Simple prototype
    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# Run FGSM attack
def fgsm_attack(model, test_loader, epsilon=0.2):
    fmodel = fb.PyTorchModel(model, bounds=(0,1))
    
    correct = 0
    total = 0
    adv_images = []

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        # Create adversarial examples
        attack = fb.attacks.FGSM()
        raw, clipped, is_adv = attack(fmodel, images, labels, epsilons=epsilon)
        
        # Get model predictions on adversarial images
        outputs = model(clipped)
        _, predicted = torch.max(outputs.data, 1)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Save first batch of adv images for visualization
        if len(adv_images) == 0:
            adv_images.append((images[0].cpu(), clipped[0].cpu(), labels[0].item(), predicted[0].item()))
    
    acc = correct / total
    return acc, adv_images
