use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let lazy: LazyLock<Box<u8>> = LazyLock::from(Box::new(x));
    assert!(LazyLock::get(&lazy).is_some());
    assert!(**lazy == x);
}
