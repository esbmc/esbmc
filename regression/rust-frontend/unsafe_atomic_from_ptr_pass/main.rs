use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU8, Ordering};

fn main() {
    let mut flag = false;
    let a = unsafe { AtomicBool::from_ptr(&mut flag) };
    a.store(true, Ordering::SeqCst);
    assert!(flag);

    let mut byte = esbmc::any_u8();
    let b = unsafe { AtomicU8::from_ptr(&mut byte) };
    let old = b.fetch_add(1, Ordering::Relaxed);
    assert!(byte == old.wrapping_add(1));

    let mut word = 5u32;
    let w = unsafe { AtomicU32::from_ptr(&mut word) };
    assert!(w.compare_exchange(5, 9, Ordering::SeqCst, Ordering::Relaxed) == Ok(5));
    assert!(word == 9);

    let mut wide = -4i64;
    let d = unsafe { AtomicI64::from_ptr(&mut wide) };
    assert!(d.fetch_sub(1, Ordering::SeqCst) == -4);
    assert!(wide == -5);

    let mut first = 7u8;
    let mut second = 8u8;
    let mut slot: *mut u8 = &mut first;
    let p = unsafe { AtomicPtr::from_ptr(&mut slot) };
    p.store(&mut second, Ordering::SeqCst);
    assert!(slot == &mut second as *mut u8);
}
