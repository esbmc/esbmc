use std::mem::MaybeUninit;

fn make(b: bool) -> MaybeUninit<u32> {
    if b {
        MaybeUninit::new(1)
    } else {
        MaybeUninit::uninit()
    }
}
fn main() {
    let u = make(esbmc::any_bool());
    let x = unsafe { u.as_ptr().read() };
    assert!(x == x);
}
