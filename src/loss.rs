use super::Matrix;

pub fn mse(y_true: &Matrix, y_pred: &Matrix) -> f32 {
    (&y_true.array - &y_pred.array)
        .mapv(|x| x.powi(2))
        .mean()
        .unwrap_or(0.0)
}

pub fn mse_prime(y_true: &Matrix, y_pred: &Matrix) -> Matrix {
    let n = y_true.array.len() as f32;
    let array = (&y_pred.array - &y_true.array).mapv(|x| 2.0 * x / n);
    Matrix { array }
}
