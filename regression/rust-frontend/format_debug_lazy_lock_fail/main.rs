use std::sync::LazyLock;

fn main() {
    let cell = LazyLock::new(|| 3u8);
    let s = format!("{cell:?}");
    assert!(s == "LazyLock(3)");
}
