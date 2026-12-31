use std::mem::MaybeUninit;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let r: Arc<[MaybeUninit<u8>]> = Arc::new([MaybeUninit::new(1), MaybeUninit::uninit()]);
    let r = unsafe { r.assume_init() };
    assert!(r[0] == 1 && x == x);
}
