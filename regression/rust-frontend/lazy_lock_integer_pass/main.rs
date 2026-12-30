use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let lazy: LazyLock<u8, u64> = LazyLock::from(x);
    assert!(LazyLock::get(&lazy) == Some(&x));
}
