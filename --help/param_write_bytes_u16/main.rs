#![allow(unused)]
use core::ptr::NonNull;

fn run(mut X: [u16; 4]) {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u16();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u16).add(k);
        p.write_bytes(1, 1);
        assert!(p.read() == u16::from_ne_bytes([1; size_of::<u16>()]));
    }
}

fn main() {
    run([1, 2, 3, 4]);
}
