pub fn vector_tanh(matrix: &super::Matrix) -> super::Matrix {
    super::Matrix { array: matrix.array.mapv(|x| x.tanh()) }
}

pub fn vector_tanh_prime(matrix: &super::Matrix) -> super::Matrix {
    super::Matrix { array: matrix.array.mapv(|x| 1.0 - x.tanh().powi(2)) }
}
