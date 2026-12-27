#![allow(unused)]
use core::ptr::NonNull;

fn main() {
    let mut X: [u64; 4] = [1, 2, 3, 4];
    let mut calls = 0u32;
    let mut run = move || {
    calls += 1;
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u64();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u64).add(k);
        p.write_bytes(1, 1);
        assert!(p.read() == u64::from_ne_bytes([1; size_of::<u64>()]));
    }
}
;
    run();
}
