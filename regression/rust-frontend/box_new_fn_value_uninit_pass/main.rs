use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    let b = Some(MaybeUninit::new(x)).map(Box::new).unwrap();
    let b = unsafe { b.assume_init() };
    assert!(*b == x);
}
