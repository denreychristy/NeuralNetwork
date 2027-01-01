use ndarray::Array2;
use rand::RngExt;

#[derive(Clone)]
pub struct Matrix {
    pub array: Array2<f32>,
}

impl Matrix {
    pub fn add(&self, other: &Matrix) -> Self {
        Self { array: &self.array + &other.array }
    }

    pub fn dot(&self, other: &Matrix) -> Self {
        Self { array: self.array.dot(&other.array) }
    }

    pub fn mul(&self, other: &Matrix) -> Self {
        Self { array: &self.array * &other.array }
    }

    pub fn scale(&self, factor: f32) -> Self {
        Self { array: &self.array * factor }
    }

    pub fn transpose(&self) -> Self {
        Self { array: self.array.t().to_owned() }
    }

    pub fn from_data(data: Vec<Vec<f32>>) -> Self {
        let rows = data.len();
        let cols = if rows > 0 { data[0].len() } else { 0 };
        let flat_data: Vec<f32> = data.into_iter().flatten().collect();
        let array = Array2::from_shape_vec((rows, cols), flat_data)
            .expect("Dimension mismatch in Matrix::from_data");

        Self { array }
    }

    pub fn random(rows: usize, cols: usize, lb: f32, ub: f32) -> Self {
        let mut rng = rand::rng();
        Self {
            array: Array2::from_shape_fn((rows, cols), |_| rng.random_range(lb..=ub)),
        }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { array: Array2::<f32>::zeros((rows, cols)) }
    }

    pub fn to_vec(&self) -> Vec<Vec<f32>> {
        (0..self.array.nrows())
            .map(|r| (0..self.array.ncols()).map(|c| self.array[[r, c]]).collect())
            .collect()
    }
}
