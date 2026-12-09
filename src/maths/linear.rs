use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place;
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::linalg::triangular_inverse::invert_lower_triangular;
use faer::{Accum, ColMut, Mat, MatRef, Par, Spec};

use crate::maths::cast::narrow;

/// Adds `weight * rowsᵀ rows` to the lower triangle of `gram`. `rows` is one row after another.
pub(crate) fn add_gram(gram: &mut Mat<f64>, rows: &[f64], weight: f64) {
    let width = gram.nrows();
    let rows = MatRef::from_row_major_slice(rows, rows.len() / width, width);
    matmul(
        gram.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Add,
        rows.transpose(),
        BlockStructure::Rectangular,
        rows,
        BlockStructure::Rectangular,
        weight,
        Par::Seq,
    );
}

/// The `x` in `matrix x = right`, or `None` if rounding errors or overflow get in the way. `matrix`
/// is symmetric and positive definite, and only its lower triangle is read.
pub(crate) fn solve(mut matrix: Mat<f64>, mut right: Vec<f64>) -> Option<Vec<f64>> {
    let scratch = cholesky_in_place_scratch::<f64>(matrix.nrows(), Par::Seq, Spec::default());
    let mut memory = MemBuffer::new(scratch);
    let memory = MemStack::new(&mut memory);
    cholesky_in_place(
        matrix.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        memory,
        Spec::default(),
    )
    .ok()?;
    let column = ColMut::from_slice_mut(&mut right).as_mat_mut();
    solve_in_place(matrix.as_ref(), column, Par::Seq, memory);
    right.iter().all(|x| x.is_finite()).then_some(right)
}

/// The inverse of a symmetric positive definite matrix, or `None` if it isn't one. Reads and writes
/// only the lower triangle. Uses every core.
///
/// With `matrix = L Lᵀ`, the inverse is `L⁻ᵀ L⁻¹`. faer's own `inverse` does the same with a third
/// matrix of this size; this one puts the result where `L` was.
pub(crate) fn invert(mut matrix: Mat<f64>) -> Option<Mat<f64>> {
    let n = matrix.nrows();
    let par = Par::rayon(0);
    let scratch = cholesky_in_place_scratch::<f64>(n, par, Spec::default());
    cholesky_in_place(
        matrix.as_mut(),
        LltRegularization::default(),
        par,
        MemStack::new(&mut MemBuffer::new(scratch)),
        Spec::default(),
    )
    .ok()?;
    let mut factor_inverse = Mat::zeros(n, n);
    invert_lower_triangular(factor_inverse.as_mut(), matrix.as_ref(), par);
    matmul(
        matrix.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        factor_inverse.transpose(),
        BlockStructure::TriangularUpper,
        factor_inverse.as_ref(),
        BlockStructure::TriangularLower,
        1.0,
        par,
    );
    Some(matrix)
}

/// `matrix⁻¹ rightᵀ`, transposed, so that row `i` is in column `i` of `right`. Row by row, as `f32`.
/// `None` if `matrix` isn't symmetric positive definite, whose lower triangle is all that is read.
/// Uses every core.
pub(crate) fn solve_rows(mut matrix: Mat<f64>, mut right: Mat<f64>) -> Option<Vec<f32>> {
    let n = matrix.nrows();
    let par = Par::rayon(0);
    let scratch = cholesky_in_place_scratch::<f64>(n, par, Spec::default());
    let mut memory = MemBuffer::new(scratch);
    let stack = MemStack::new(&mut memory);
    cholesky_in_place(
        matrix.as_mut(),
        LltRegularization::default(),
        par,
        stack,
        Spec::default(),
    )
    .ok()?;
    solve_in_place(matrix.as_ref(), right.as_mut().transpose_mut(), par, stack);
    drop(matrix);
    let weights: Vec<f32> = (0..n)
        .flat_map(|row| {
            right
                .col_as_slice(row)
                .iter()
                .copied()
                .map(narrow)
                .collect::<Vec<_>>()
        })
        .collect();
    weights.iter().all(|w| w.is_finite()).then_some(weights)
}
