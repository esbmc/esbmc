use std::mem::MaybeUninit;
use std::sync::Arc;

fn main() {
    let r: Arc<[MaybeUninit<u8>]> = Arc::new([MaybeUninit::new(1), MaybeUninit::new(2)]);
    let r = unsafe { r.assume_init() };
    assert!(r[0] == 1);
}
