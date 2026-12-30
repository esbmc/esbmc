use std::sync::LazyLock;

static TABLE: LazyLock<[u16; 3]> = LazyLock::new(|| [1, 2, 3].map(|v| v * v));

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(TABLE[i] != 9);
}
