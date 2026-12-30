use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let lazy = LazyLock::new(|| (x > 3, &x));
    if x > 1 {
        assert!(lazy.0 == (x > 3));
    }
    let moved = lazy;
    let p = &raw const moved;
    let seen = unsafe { &*p };
    assert!(*seen.1 != 5);
}
