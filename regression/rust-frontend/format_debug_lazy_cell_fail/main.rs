use std::cell::LazyCell;

fn main() {
    let cell = LazyCell::new(|| 3u8);
    let s = format!("{cell:?}");
    assert!(s == "LazyCell(3)");
}
