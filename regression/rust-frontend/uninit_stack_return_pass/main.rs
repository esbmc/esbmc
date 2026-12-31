use std::mem::MaybeUninit;

fn make(b: bool) -> MaybeUninit<u32> {
    if b {
        MaybeUninit::new(1)
    } else {
        MaybeUninit::uninit()
    }
}
fn main() {
    let b = esbmc::any_bool();
    let u = make(b);
    if b {
        assert!(unsafe { u.as_ptr().read() } == 1);
    }
}
