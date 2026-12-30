use std::mem::MaybeUninit;

fn main() {
    let buf = [MaybeUninit::<std::convert::Infallible>::uninit(); 1];
    let s = unsafe { buf.assume_init_ref() };
    assert!(s.len() == 1);
}
