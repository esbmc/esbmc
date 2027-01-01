// The crate is named `alloc`: its static is not the one that `Arc::default` uses.
use std::sync::Arc;

mod sync {
    use std::cell::Cell;

    pub struct Count(pub Cell<u8>);
    unsafe impl Sync for Count {}
    pub static STATIC_INNER_SLICE: Count = Count(Cell::new(7));
}

fn main() {
    let a: Arc<[u8]> = Arc::default();
    sync::STATIC_INNER_SLICE.0.set(9);
    assert!(Arc::strong_count(&a) == 2);
    assert!(sync::STATIC_INNER_SLICE.0.get() == 9);
}
