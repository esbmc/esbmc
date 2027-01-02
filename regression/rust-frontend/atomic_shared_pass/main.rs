use std::sync::atomic::{AtomicU32, Ordering};

fn bump(counter: &AtomicU32, n: u32) -> u32 {
    counter.fetch_add(n, Ordering::Relaxed)
}

fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n < 1000);
    let c = AtomicU32::new(0);
    let r = &c;
    assert!(bump(r, n) == 0);
    assert!(bump(&c, n) == n);
    assert!(r.load(Ordering::SeqCst) == 2 * n);
    let mut d = AtomicU32::new(5);
    *d.get_mut() += n;
    assert!(d.load(Ordering::SeqCst) == 5 + n);
}
