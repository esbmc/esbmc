use std::sync::Arc;

fn main() {
    let mut a = Arc::new(1u8);
    let b = Arc::clone(&a);
    *Arc::make_mut(&mut a) = 2;
    assert!(*b == 2);
}
