use std::sync::Arc;

// The value is dropped, but the counts stay allocated for the forgotten `Weak`.
fn main() {
    let a = Arc::new(esbmc::any_u8());
    std::mem::forget(Arc::downgrade(&a));
}
