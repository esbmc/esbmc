use std::cell::Cell;
fn first(n: u8) -> u8 {
    thread_local! { static SEEN: Cell<u8> = const { Cell::new(1) }; }
    SEEN.replace(n)
}
fn main() {
    let n = esbmc::any_u8();
    {
        thread_local! { static SEEN: Cell<u8> = const { Cell::new(2) }; }
        assert!(SEEN.replace(n) == 2);
    }
    {
        thread_local! { static SEEN: Cell<u8> = const { Cell::new(3) }; }
        assert!(SEEN.get() == 3);
    }
    assert!(first(n) == 1);
    assert!(first(0) == n);
}
