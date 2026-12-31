use std::mem::MaybeUninit;

static mut X: MaybeUninit<u32> = MaybeUninit::uninit();
fn main() {
    unsafe {
        X = MaybeUninit::new(4);
        let p = &raw const X;
        assert!(*(*p).as_ptr() == 4);
    }
}
