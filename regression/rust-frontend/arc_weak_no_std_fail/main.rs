#![no_std]
extern crate alloc;
extern crate std;
use alloc::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let w = Arc::downgrade(&a);
    drop(a);
    assert!(w.upgrade().is_some());
}
