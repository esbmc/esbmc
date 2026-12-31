use std::sync::Arc;

fn main() {
    let r: Arc<[u64]> = Arc::from(&[1u64, 2][..]);
    let p = r.as_ptr();
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    assert!(unsafe { *p.wrapping_add(i) } == i as u64 + 1);
}
