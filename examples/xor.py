from rust import Network

# Create XOR dataset
inputs = [
	[0.0, 0.0],
	[0.0, 1.0],
	[1.0, 0.0],
	[1.0, 1.0]
]

outputs = [
	[0.0],
	[1.0],
	[1.0],
	[0.0]
]

# Initialize and train network
network = Network([2, 3, 1])
loss = network.train(
	input_data=inputs,
	target=outputs,
	epochs=10000,
	learning_rate=0.1
)

# Make predictions
predictions = network.predict(inputs)
print('Predictions:', predictions)