use std::ptr;

fn main() {
    let x = esbmc::any_f64();
    let (from, to) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(from <= 2 && to <= 2);
    let mut a = [x, 1.0, 2.0, 3.0];
    let b = a;
    unsafe { ptr::copy(a.as_ptr().add(from), a.as_mut_ptr().add(to), 2) };
    assert!(a[to + 1] == b[to + 1]);
}
