fn main() {
    // Saturates to i128::MAX, not one below it.
    assert!(1e40f64 as i128 == i128::MAX - 1);
}
