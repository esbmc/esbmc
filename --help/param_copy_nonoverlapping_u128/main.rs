#![allow(unused)]
use core::ptr::NonNull;

fn run(mut X: [u128; 4]) {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u128();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u128).add(k);
        core::ptr::copy_nonoverlapping(&raw const o, p, 1);
        assert!(p.read() == v);
    }
}

fn main() {
    run([1, 2, 3, 4]);
}
