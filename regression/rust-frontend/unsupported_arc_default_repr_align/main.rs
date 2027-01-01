use std::sync::Arc;

#[repr(align(32))]
struct Wide(#[allow(dead_code)] u8);

// Too aligned for alloc's static: `default` allocates.
fn main() {
    let a: Arc<[Wide]> = Arc::default();
    assert!(a.is_empty() && Arc::strong_count(&a) == 1);
}
