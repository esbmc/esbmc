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
        NonNull::new_unchecked(&raw mut o).copy_to(NonNull::new_unchecked(p), 1);
        assert!(p.read() == v);
    }
}
