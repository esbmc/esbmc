use std::sync::Arc;

fn main() {
    let r: Arc<[u16]> = Arc::from(&[1u16, 2][..]);
    let p = r.as_ptr();
    assert!(unsafe { *p } == 1);
    drop(r);
    let _x = unsafe { *p };
}
