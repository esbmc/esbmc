#![allow(unused)]
use core::ptr::NonNull;

fn main() {
    let mut X: [usize; 4] = [1, 2, 3, 4];
    let mut calls = 0u32;
    let mut run = move || {
    calls += 1;
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_usize();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut usize).add(k);
        NonNull::new_unchecked(&raw mut o).copy_to(NonNull::new_unchecked(p), 1);
        assert!(p.read() == v);
    }
}
;
    run();
}
