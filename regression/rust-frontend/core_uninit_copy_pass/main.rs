use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    // The second element may be copied, as nothing reads it.
    let from = [MaybeUninit::new(x), MaybeUninit::uninit()];
    let mut to = [MaybeUninit::new(1u32); 3];
    to[1..].copy_from_slice(&from);
    assert!(unsafe { to[0].assume_init() } == 1);
    assert!(unsafe { to[1].assume_init() } == x);
}
