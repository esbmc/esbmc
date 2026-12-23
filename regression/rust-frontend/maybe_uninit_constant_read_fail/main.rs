use std::mem::MaybeUninit;

const EMPTY: MaybeUninit<u8> = MaybeUninit::uninit();

fn main() {
    let empty = EMPTY;
    // Undefined behaviour in Rust: the byte is not zero, it has no value.
    assert!(unsafe { *empty.as_ptr() } == 0);
}
