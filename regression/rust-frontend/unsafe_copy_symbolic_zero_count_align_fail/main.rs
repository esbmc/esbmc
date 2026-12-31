// esbmc#13179: only the empty copy starts at a misaligned address.
use std::ptr::NonNull;

fn main() {
    let mut a = [1u32, 2, 3];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let shift = if n == 0 { 2 } else { 4 };
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    let q = unsafe { p.byte_add(shift) };
    unsafe { p.copy_from(q, n) };
    assert!(a[2] == 3);
}
