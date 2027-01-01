use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let from = [MaybeUninit::new(1), MaybeUninit::new(x)];
    let mut to = [MaybeUninit::uninit(); 2];
    to.copy_from_slice(&from);
    assert!(unsafe { to[1].assume_init() } != 200);
}
