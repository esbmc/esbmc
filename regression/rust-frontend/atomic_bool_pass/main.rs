use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

fn main() {
    let p = esbmc::any_bool();
    let q = esbmc::any_bool();
    let a = AtomicBool::new(p);
    assert!(a.load(Ordering::SeqCst) == p);
    assert!(a.fetch_and(q, Ordering::SeqCst) == p);
    assert!(a.fetch_or(q, Ordering::SeqCst) == (p & q));
    assert!(a.fetch_xor(true, Ordering::SeqCst) == q);
    assert!(a.fetch_nand(p, Ordering::SeqCst) == !q);
    assert!(a.swap(q, Ordering::SeqCst) == !(!q & p));
    assert!(a.compare_exchange(q, p, Ordering::SeqCst, Ordering::Relaxed) == Ok(q));
    assert!(a.compare_exchange(!p, q, Ordering::SeqCst, Ordering::Acquire) == Err(p));

    let current = esbmc::any_u8();
    let new = esbmc::any_u8();
    let c = AtomicU8::new(esbmc::any_u8());
    let old = c.load(Ordering::SeqCst);
    match c.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire) {
        Ok(v) => assert!(v == current && old == current && c.load(Ordering::SeqCst) == new),
        Err(v) => assert!(v == old && old != current && c.load(Ordering::SeqCst) == old),
    }
    match c.compare_exchange_weak(current, new, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(v) => assert!(v == current && c.load(Ordering::SeqCst) == new),
        Err(v) => assert!(c.load(Ordering::SeqCst) == v),
    }
}
