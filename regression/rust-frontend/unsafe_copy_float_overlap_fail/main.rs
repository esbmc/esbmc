use std::ptr;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut a = [1.0f64, 2.0, 3.0, 4.0];
    let p = a.as_mut_ptr();
    unsafe { ptr::copy_nonoverlapping(p, p.add(1), n) };
}
