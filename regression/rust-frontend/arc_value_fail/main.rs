use std::sync::Arc;

fn main() {
    let x = esbmc::any_u16();
    let a = Arc::new(x);
    let b = Arc::clone(&a);
    assert!(*b != x);
}
