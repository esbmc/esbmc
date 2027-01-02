use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    let mut v = vec![D(0), D(x)];
    v.retain(|d| d.0 != 0);
    assert!(DROPS.load(Ordering::Relaxed) == 1);
    assert!(v.len() == 1 && v[0].0 == x);
    drop(v);
    assert!(DROPS.load(Ordering::Relaxed) == 3);
}
