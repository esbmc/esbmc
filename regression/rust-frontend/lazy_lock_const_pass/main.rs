use std::sync::LazyLock;

const LAZY: LazyLock<u8> = LazyLock::new(|| 4);

fn main() {
    let lazy = LAZY;
    assert!(*lazy == 4);
}
