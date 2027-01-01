use std::mem::MaybeUninit;

extern "C" {
    fn inspect(x: &u32) -> bool;
}

fn main() {
    let f: unsafe extern "C" fn(&u32) -> bool = inspect;
    let x = MaybeUninit::<u32>::uninit();
    unsafe {
        let r = &*x.as_ptr();
        f(r);
    }
}
