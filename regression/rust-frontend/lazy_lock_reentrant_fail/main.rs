use std::sync::LazyLock;

static LAZY: LazyLock<u8> = LazyLock::new(|| *LAZY + 1);

fn main() {
    let _ = *LAZY;
}
