from rust import Network
from mnist import MNIST
import numpy as np

# Load MNIST dataset
mndata = MNIST('data/')
images, labels = mndata.load_training()

# Preprocess data
X = [ [float(pixel)/255.0 for pixel in img] for img in images ]
Y = [ [1.0 if i == label else 0.0 for i in range(10)] for label in labels ]

# Initialize network
network = Network([784, 128, 64, 10])

# Train network
loss = network.train(
    input_data=X,
    target=Y,
    epochs=1000,
    learning_rate=0.01
)

print('Final Loss:', loss)