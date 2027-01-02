use std::ptr;

fn main() {
    let x = esbmc::any_f32();
    let n = esbmc::any_usize();
    esbmc::assume(n <= 5);
    let a = [x, 1.0, 2.0, 3.0];
    let mut b = [0.0f32; 4];
    unsafe { ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), n) };
    assert!(b[1] == 0.0 || b[1] == 1.0);
}
