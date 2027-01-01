use std::rc::Rc;
use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let p = Arc::into_raw(a) as *const [u8; 0];
    let b = unsafe { Rc::from_raw(p) };
    assert!(b.is_empty());
}
