struct Z;

fn main() {
    // No memory is allocated, so none is leaked.
    std::mem::forget(Box::new(Z));
    let p = Box::into_raw(Box::new([0u64; 0]));
    assert!(p as usize % 8 == 0);
}
