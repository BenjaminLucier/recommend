use crate::maths::cast::as_f64;

/// Small random factors to start from, the same for the same seed on every machine: `SplitMix64`,
/// spread evenly around 0, and smaller the more factors there are.
pub(crate) fn starting_factors(n_factors: usize, seed: u64) -> impl Iterator<Item = f64> {
    let size = 0.1 / as_f64(n_factors).sqrt();
    let mut state = seed;
    std::iter::repeat_with(move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut bits = state;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        bits ^= bits >> 31;
        // The top 32 bits, as -1 to 1.
        (f64::from((bits >> 32) as u32) / f64::from(u32::MAX) * 2.0 - 1.0) * size
    })
}
