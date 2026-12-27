#![allow(unused)]
use core::ptr::NonNull;

static mut X: [u8; 4] = [1, 2, 3, 4];

fn main() {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u8();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u8).add(k);
        core::ptr::copy_nonoverlapping(&raw const o, p, 1);
        assert!(p.read() == v);
    }
}
