use std::mem::MaybeUninit;

static mut X: MaybeUninit<u32> = MaybeUninit::uninit();
fn main() {
    unsafe {
        let p = &raw const X;
        let x = *(*p).as_ptr();
        assert!(x == x);
    }
}
