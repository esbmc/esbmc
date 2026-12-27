#![allow(unused)]
use core::ptr::NonNull;

fn run(X: [usize; 4]) {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_usize();
    let mut o = v;
    unsafe {
        let p = (&raw const X as *mut usize).add(k);
        p.write_bytes(1, 1);
        assert!(p.read() == usize::from_ne_bytes([1; size_of::<usize>()]));
    }
}

fn main() {
    run([1, 2, 3, 4]);
}
