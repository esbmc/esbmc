// The box holds bytes that were never written, as its argument does.
use std::mem::MaybeUninit;

fn main() {
    let b = Some(MaybeUninit::<u32>::uninit()).map(Box::new).unwrap();
    let value = unsafe { *b.as_ptr() };
    assert!(value == value);
}
