#![allow(unused)]
use core::ptr::NonNull;

#[repr(transparent)]
struct Guard([u128; 4]);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0 = [0; 4];
    }
}

fn main() {
    let mut X = Guard([1, 2, 3, 4]);
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_u128();
    let mut o = v;
    unsafe {
        let p = (&raw mut X as *mut u128).add(k);
        p.write_bytes(1, 1);
        assert!(p.read() == u128::from_ne_bytes([1; size_of::<u128>()]));
    }
}
