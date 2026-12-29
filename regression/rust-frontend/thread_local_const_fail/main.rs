use std::cell::Cell;
thread_local! {
    static LIMIT: u32 = const { 40 + 2 };
    static LAST: Cell<i32> = const { Cell::new(-1) };
}
fn main() {
    let x = esbmc::any_i32();
    assert!(LAST.get() == -1);
    let before = LAST.replace(x);
    assert!(before == -1);
    LIMIT.with(|&l| assert!(l == 42));
    assert!(LAST.get() == -1);
}
