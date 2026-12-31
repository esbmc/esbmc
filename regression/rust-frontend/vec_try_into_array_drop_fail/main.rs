use std::convert::TryFrom;
use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct D(u8);

impl Drop for D {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let x = esbmc::any_u8();
    let v = vec![D(x), D(2)];
    let Ok([a, b]) = <[D; 2]>::try_from(v) else {
        panic!()
    };
    assert!(DROPS.load(Ordering::Relaxed) == 0);
    assert!(a.0 == x && b.0 == 2);
    drop(a);
    drop(b);
    assert!(DROPS.load(Ordering::Relaxed) == 4);
}
