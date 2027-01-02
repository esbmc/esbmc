use std::ptr;

fn main() {
    let x = esbmc::any_f32();
    let n = esbmc::any_usize();
    esbmc::assume(n <= 4);
    let a = [x, 1.0, 2.0, 3.0];
    let mut b = [0.0f32; 4];
    unsafe { ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), n) };
    assert!(n == 0 || b[0] == x || (x.is_nan() && b[0].is_nan()));
    assert!(b[3] == if n == 4 { 3.0 } else { 0.0 });
}
