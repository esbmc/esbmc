use std::mem::MaybeUninit;
fn f(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    x
}
fn main() {
    let mut slot = MaybeUninit::<u32>::uninit();
    slot.write(f(1));
    assert!(unsafe { slot.assume_init() } == 1);
}
