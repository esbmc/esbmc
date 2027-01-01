use std::ptr;

fn main() {
    let (from, to) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(from <= 1 && to <= 1);
    let mut floats = [0.0f32; 2];
    let x = esbmc::any_u16();
    let mut a = [x, 2, 3, 4];
    let b = a;
    unsafe {
        ptr::copy([1.0f32, 2.0].as_ptr(), floats.as_mut_ptr(), 2);
        ptr::copy(a.as_ptr().add(from), a.as_mut_ptr().add(to), 3);
    }
    assert!(floats[1] == 2.0 && a[to] == b[from]);
    assert!(a[to + 2] == b[from + 2]);
}
