use std::sync::LazyLock;

fn main() {
    let cell = LazyLock::new(|| 3u8);
    assert!(format!("{cell:?}") == "LazyLock(<uninit>)");
    assert!(*cell == 3);
    assert!(format!("{cell:?}") == "LazyLock(3)");
}
