use std::ptr;

fn main() {
    let x = esbmc::any_f32();
    let (from, to) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(from <= 2 && to >= 1 && to <= 2);
    let mut a = [x, 1.0, 2.0, 3.0];
    unsafe { ptr::copy(a.as_ptr().add(from), a.as_mut_ptr().add(to), 2) };
    assert!(!a[to].is_nan());
}
