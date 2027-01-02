use std::mem::MaybeUninit;

extern "C" {
    fn f(x: &u32) -> u32;
}

fn main() {
    let x = MaybeUninit::<u32>::uninit();
    unsafe {
        let r = &*x.as_ptr();
        f(r);
    }
}
