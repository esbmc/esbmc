#![allow(unused)]
use core::ptr::NonNull;

fn main() {
    let mut X: [u32; 4] = [1, 2, 3, 4];
    let mut calls = 0u32;
    let mut run = move || {
    calls += 1;
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u32();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u32).add(k);
        p.write_bytes(1, 1);
        assert!(p.read() == u32::from_ne_bytes([1; size_of::<u32>()]));
    }
}
;
    run();
}
