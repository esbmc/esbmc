use std::ptr::NonNull;

fn main() {
    let n = esbmc::any_usize();
    let c = esbmc::any_usize();
    esbmc::assume(n <= c);
    let units = unsafe { Vec::from_raw_parts(NonNull::<()>::dangling().as_ptr(), n, c) };
    assert!(units.len() == n);
    let mut v = unsafe { Vec::from_raw_parts(NonNull::<u64>::dangling().as_ptr(), 0, 0) };
    assert!(v.is_empty());
    v.push(3);
    assert!(v[0] == 3);
}
