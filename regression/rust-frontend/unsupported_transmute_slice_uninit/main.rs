use std::mem::MaybeUninit;

fn main() {
    let src = [1u8, 2];
    let s: &[MaybeUninit<u8>] = unsafe { std::mem::transmute(&src[..]) };
    assert!(s.len() == 2);
}
