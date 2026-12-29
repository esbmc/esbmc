use std::mem::MaybeUninit;

const SEVEN: MaybeUninit<u32> = MaybeUninit::new(7);

fn main() {
    let x = esbmc::any_u32();
    let seven = SEVEN;
    esbmc::assume(x > 5);
    assert!(x >= unsafe { *seven.as_ptr() });
}
