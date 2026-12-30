use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let mut lazy = LazyLock::new(move || x);
    assert!(LazyLock::get(&lazy).is_none());
    assert!(LazyLock::get_mut(&mut lazy).is_none());
    *lazy ^= 3;
    assert!(LazyLock::get(&lazy) == Some(&(x ^ 3)));
    *LazyLock::force_mut(&mut lazy) ^= 3;
    assert!(LazyLock::get_mut(&mut lazy) == Some(&mut { x }));
}
