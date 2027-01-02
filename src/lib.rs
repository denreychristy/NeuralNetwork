use pyo3::prelude::*;
use rand::RngExt;

mod matrix;
mod layer;
mod activation;
pub mod loss;

pub use matrix::*;
pub use layer::*;
pub use activation::*;
pub use loss::*;

#[pymodule]
fn rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Network>()?;
    Ok(())
}

#[pyclass]
pub struct Network {
    #[allow(dead_code)]
    structure: Vec<usize>,
    layers: Vec<layer::Layer>,
}

#[pymethods]
impl Network {
    #[new]
    fn new(structure: Vec<usize>) -> Self {
        let mut layers: Vec<layer::Layer> = Vec::new();
        for l in 0..(structure.len() - 1) {
            layers.push(layer::Layer::FullyConnectedLayer(layer::FullyConnectedLayer::new(
                structure[l],
                structure[l + 1],
            )));
            layers.push(Layer::ActivationLayer(layer::ActivationLayer::new(
                vector_tanh,
                vector_tanh_prime,
            )));
        }

        Self { structure, layers }
    }

    fn predict(&mut self, input_data: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let input_matrix = Matrix::from_data(input_data);
        let result_matrix = self.forward_internal(&input_matrix);
        result_matrix.to_vec()
    }

    #[pyo3(signature = (input_data, target, epochs, learning_rate, update_frequency = 1000))]
    fn train(
        &mut self,
        input_data: Vec<Vec<f32>>, 
        target: Vec<Vec<f32>>, 
        epochs: u32,
        learning_rate: f32,
        update_frequency: usize,
    ) -> f32 {
        let inputs = Matrix::from_data(input_data);
        let outputs = Matrix::from_data(target);

        let mut err = 0.0;
        for e in 1..=epochs {
            let predictions = self.forward_internal(&inputs);
            err = loss::mse(&outputs, &predictions);

            let mut error = loss::mse_prime(&outputs, &predictions);

            for layer in self.layers.iter_mut().rev() {
                error = layer.backward(error, learning_rate);
            }

            if (e as usize) % update_frequency == 0 || e == epochs {
                println!("Epoch {}: MSE Loss {}", e, err);
            }
        }

        err
    }
}

impl Network {
    fn forward_internal(&mut self, inputs: &Matrix) -> Matrix {
        let mut current = inputs.clone();
        for layer in &mut self.layers {
            current = layer.forward(current);
        }
        current
    }
}
