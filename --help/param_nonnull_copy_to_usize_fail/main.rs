#![allow(unused)]
use core::ptr::NonNull;

fn run(X: [usize; 4]) {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_usize();
    let mut o = v;
    unsafe {
        let p = (&raw const X as *mut usize).add(k);
        NonNull::new_unchecked(&raw mut o).copy_to(NonNull::new_unchecked(p), 1);
        assert!(p.read() == v);
    }
}

fn main() {
    run([1, 2, 3, 4]);
}
