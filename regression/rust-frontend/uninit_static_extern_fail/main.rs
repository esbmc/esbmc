use std::mem::MaybeUninit;

extern "C" {
    static mut E: u32;
    fn f();
}

fn main() {
    unsafe {
        let p = &raw mut E as *mut MaybeUninit<u32>;
        f();
        *p = MaybeUninit::uninit();
        let v = E;
        assert!(v == v);
    }
}
