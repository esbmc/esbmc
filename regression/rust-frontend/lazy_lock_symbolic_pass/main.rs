use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let lazy = LazyLock::new(|| x / 2);
    if x > 100 {
        assert!(*lazy > 49);
    }
    assert!(LazyLock::force(&lazy) == &(x / 2));
}
