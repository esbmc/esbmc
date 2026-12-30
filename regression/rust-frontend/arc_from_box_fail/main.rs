use std::sync::Arc;

fn main() {
    let a: Arc<u32> = Arc::from(Box::new(esbmc::any_u32()));
    assert!(*a != 7);
}
