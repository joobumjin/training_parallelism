import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import vgg16

from .. import utils

def get_vgg(learning_rate: float = 0.001, remove_avg_pool: bool = False, device: torch.device = "cpu"):
    model = vgg16(weights=None)

    # Modify the classifier to fit CIFAR-10 (10 classes)
    if remove_avg_pool:
        model.classifier[0] = nn.Linear(512, 4096)
    model.classifier[6] = nn.Linear(4096, 10)
    if remove_avg_pool:
        layers = [layer for layer in model.features] + [nn.Flatten()] + [layer for layer in model.classifier]
    else:
        layers = [layer for layer in model.features] + [model.avgpool, nn.Flatten()] + [layer for layer in model.classifier]
    model = nn.Sequential(*layers)
    model = model.to(device)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    return model, criterion, optimizer

def train_vgg16_cifar10(
    num_batches: int = 10, batch_size: int = 64, 
    learning_rate: float = 0.001, remove_avg_pool: bool = False, verbose: bool = False
) -> tuple[nn.Module, torch.Tensor]:
    """
    Trains and evaluates a VGG16 model on the CIFAR-10 dataset without any parallelism techniques.
    
    Args:
        num_batches (int): the number of batches to train for; defaults to 10
        batch_size (int): the number of data points processed in one epoch of
        training; defaults to 64
        learning_rate (float): the learning rate of the optimizer; defaults to 0.001
        remove_avg_pool (bool): whether to train with the average pooling layer removed
        from VGG16
        verbose (bool): whether to provide information print statements about training;
        defaults to False
    Returns:
        tuple[nn.Module, torch.Tensor]: the trained model and the output tensor of the
        model of the next batch in the training data loader
    """
    device = torch.device("cpu")

    # Load CIFAR-10 dataset
    train_dataset = utils.get_train_dataset()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    # Load the VGG16 model
    utils.seed_everything(1390)
    model, criterion, optimizer = get_vgg(learning_rate, remove_avg_pool, device)    

    if verbose:
        print(f"Starting training for {num_batches} batches...")

    # Training loop
    model.eval()
    for i, (inputs, labels) in enumerate(train_loader):
        if num_batches == i:
            output_tensor = model(inputs)
            break
        start = time.time()
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad() # zero the parameter gradients

        # Forward + backward + optimize
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        end = time.time()
        if verbose:
            print(f"Batch {i + 1}/{num_batches}:\n"
                f" - batch loss: {loss.item():.3f}\n"
                f" - time: {end - start:.3f} sec")

    if verbose:
        print("Finished training")
    return model, output_tensor