use std::mem::MaybeUninit;

const EMPTY: MaybeUninit<u8> = MaybeUninit::uninit();

fn main() {
    let empty = EMPTY;
    let x = unsafe { *empty.as_ptr() };
    assert!(x == x);
}
