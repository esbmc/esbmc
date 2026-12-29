use std::mem::{transmute, MaybeUninit};

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 9);
    let wrapped: [MaybeUninit<u8>; 2] = unsafe { transmute([x, 9u8]) };
    unsafe {
        assert!(*wrapped[0].as_ptr() == 9);
    }
}
