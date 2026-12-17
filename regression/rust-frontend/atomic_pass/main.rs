use std::sync::atomic::{fence, AtomicI8, AtomicU8, Ordering};

fn main() {
    let x = esbmc::any_i8();
    let y = esbmc::any_i8();
    let a = AtomicI8::new(x);
    assert!(a.fetch_add(y, Ordering::Relaxed) == x);
    assert!(a.load(Ordering::Acquire) == x.wrapping_add(y));
    assert!(a.fetch_sub(y, Ordering::AcqRel) == x.wrapping_add(y));
    assert!(a.swap(y, Ordering::SeqCst) == x);
    assert!(a.fetch_max(x, Ordering::SeqCst) == y);
    assert!(a.fetch_min(0, Ordering::SeqCst) == x.max(y));
    assert!(a.load(Ordering::Relaxed) == x.max(y).min(0));
    fence(Ordering::SeqCst);

    let (u, v) = (x as u8, y as u8);
    let b = AtomicU8::new(u);
    b.store(v, Ordering::Release);
    assert!(b.fetch_and(u, Ordering::SeqCst) == v);
    let and = u & v;
    assert!(b.fetch_or(0x81, Ordering::SeqCst) == and);
    let or = and | 0x81;
    assert!(b.fetch_xor(v, Ordering::SeqCst) == or);
    let xor = or ^ v;
    assert!(b.fetch_nand(u, Ordering::SeqCst) == xor);
    let nand = !(xor & u);
    assert!(b.fetch_max(v, Ordering::SeqCst) == nand);
    assert!(b.fetch_min(u, Ordering::SeqCst) == nand.max(v));
    assert!(b.into_inner() == nand.max(v).min(u));
}
