use std::sync::LazyLock;

static TABLE: LazyLock<[u16; 3]> = LazyLock::new(|| [1, 2, 3].map(|v| v * v));
static NAMED: LazyLock<u8> = LazyLock::new(seven);

fn seven() -> u8 {
    7
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(usize::from(TABLE[i]) == (i + 1) * (i + 1));
    assert!(*NAMED == 7);
}
