use std::mem::MaybeUninit;

extern "C" {
    fn f(x: &mut u32);
}

fn main() {
    let mut x = MaybeUninit::<u32>::uninit();
    unsafe {
        let r = &mut *x.as_mut_ptr();
        f(r);
    }
}
