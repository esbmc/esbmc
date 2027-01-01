#![feature(box_vec_non_null)]

#[inline(never)]
fn leak(x: u32) {
    let _p = Box::into_non_null(Box::new(x));
}

// Overwrites the stack slots that held the pointer.
#[inline(never)]
fn overwrite() -> u8 {
    let bytes = std::hint::black_box([0u8; 512]);
    bytes[0]
}

fn main() {
    leak(esbmc::any_u32());
    assert!(overwrite() == 0);
}
