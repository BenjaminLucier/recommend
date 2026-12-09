use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place;
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::{Accum, ColMut, Mat, MatRef, Par, Spec};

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
