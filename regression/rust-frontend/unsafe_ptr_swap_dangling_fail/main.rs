use std::ptr;

fn main() {
    let mut a = 1u32;
    let p: *mut u32;
    {
        let mut b = 2u32;
        p = &mut b;
    }
    unsafe { ptr::swap(&mut a, p) };
}
