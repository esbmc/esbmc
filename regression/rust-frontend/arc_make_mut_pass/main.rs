use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Arc::new(x);
    *Arc::make_mut(&mut a) = x ^ 1;
    // Shared: the value is cloned first.
    let b = Arc::clone(&a);
    *Arc::make_mut(&mut a) = x ^ 2;
    assert!(*a == x ^ 2 && *b == x ^ 1);
    assert!(Arc::strong_count(&a) == 1 && Arc::strong_count(&b) == 1);
}
