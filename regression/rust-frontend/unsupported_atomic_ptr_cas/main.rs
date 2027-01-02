use std::sync::atomic::{AtomicPtr, Ordering};

fn main() {
    let mut x = 1u8;
    let mut y = 2u8;
    let p = AtomicPtr::new(&mut x as *mut u8);
    let _ = p.compare_exchange(&mut x, &mut y, Ordering::SeqCst, Ordering::SeqCst);
}
