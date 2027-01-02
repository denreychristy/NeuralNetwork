use super::Matrix;

pub trait Propagation {
    fn forward(&mut self, input: Matrix) -> Matrix;
    fn backward(&mut self, output_error: Matrix, learning_rate: f32) -> Matrix;
}

pub struct FullyConnectedLayer {
    input: Matrix,
    weights: Matrix,
    bias: Matrix,
}

impl FullyConnectedLayer {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Self {
            input: Matrix::zeros(1, input_size),
            weights: Matrix::random(input_size, output_size, -1.0, 1.0),
            bias: Matrix::random(1, output_size, -1.0, 1.0),
        }
    }
}

impl Propagation for FullyConnectedLayer {
    fn forward(&mut self, input_data: Matrix) -> Matrix {
        self.input = input_data;
        let mut out = self.input.dot(&self.weights);
        
        // Broadcast 1xN bias across B rows of the output
        for r in 0..out.array.nrows() {
            for c in 0..out.array.ncols() {
                out.array[[r, c]] += self.bias.array[[0, c]];
            }
        }
        out
    }

    fn backward(&mut self, output_error: Matrix, learning_rate: f32) -> Matrix {
        let input_error = output_error.dot(&self.weights.transpose());
        let weights_error = self.input.transpose().dot(&output_error);

        // Sum gradients along columns for batch bias updates
        let mut bias_error = Matrix::zeros(1, self.bias.array.ncols());
        for c in 0..output_error.array.ncols() {
            let sum: f32 = output_error.array.column(c).sum();
            bias_error.array[[0, c]] = sum;
        }

        self.weights = self.weights.add(&weights_error.scale(-learning_rate));
        self.bias = self.bias.add(&bias_error.scale(-learning_rate));

        input_error
    }
}

pub struct ActivationLayer {
    input: Matrix,
    activation: fn(&Matrix) -> Matrix,
    activation_prime: fn(&Matrix) -> Matrix,
}

impl ActivationLayer {
    pub fn new(
        activation: fn(&Matrix) -> Matrix,
        activation_prime: fn(&Matrix) -> Matrix,
    ) -> Self {
        Self {
            input: Matrix::zeros(1, 1),
            activation,
            activation_prime,
        }
    }
}

impl Propagation for ActivationLayer {
    fn forward(&mut self, input: Matrix) -> Matrix {
        self.input = input;
        (self.activation)(&self.input)
    }

    fn backward(&mut self, output_error: Matrix, _learning_rate: f32) -> Matrix {
        let act_prime = (self.activation_prime)(&self.input);
        act_prime.mul(&output_error) // Hadamard product for element-wise activation
    }
}

pub enum Layer {
    FullyConnectedLayer(FullyConnectedLayer),
    ActivationLayer(ActivationLayer),
}

impl Propagation for Layer {
    fn forward(&mut self, input: Matrix) -> Matrix {
        match self {
            Layer::FullyConnectedLayer(l) => l.forward(input),
            Layer::ActivationLayer(l) => l.forward(input),
        }
    }

    fn backward(&mut self, output_error: Matrix, learning_rate: f32) -> Matrix {
        match self {
            Layer::FullyConnectedLayer(l) => l.backward(output_error, learning_rate),
            Layer::ActivationLayer(l) => l.backward(output_error, learning_rate),
        }
    }
}
