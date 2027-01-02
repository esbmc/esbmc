use std::sync::Arc;

fn main() {
    let mut a = Arc::new(esbmc::any_u8());
    let w = Arc::downgrade(&a);
    let changed = Arc::get_mut(&mut a).is_some();
    drop(w);
    assert!(changed);
}
