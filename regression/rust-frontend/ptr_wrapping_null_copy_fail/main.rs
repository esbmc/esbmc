// A copy of nothing accepts the null pointer, and the path continues.
use std::ptr;

fn main() {
    let x = [esbmc::any_u32(), 2];
    let p = x.as_ptr();
    let q = p.wrapping_sub(p.addr() / 4);
    let mut d = [0u32; 2];
    unsafe { ptr::copy_nonoverlapping(q, d.as_mut_ptr(), 0) };
    assert!(x[0] != 7);
}
