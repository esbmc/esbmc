use std::ptr;

fn main() {
    let x = esbmc::any_f32();
    let (from, to) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(from <= 2 && to <= 2);
    let mut a = [x, 1.0, 2.0, 3.0];
    let b = a;
    let same = |p: f32, q: f32| p == q || (p.is_nan() && q.is_nan());
    unsafe { ptr::copy(a.as_ptr().add(from), a.as_mut_ptr().add(to), 2) };
    assert!(same(a[to], b[from]) && same(a[to + 1], b[from + 1]));
}
