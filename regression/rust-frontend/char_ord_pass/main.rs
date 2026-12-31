use std::cmp::Ordering;

fn main() {
    let a = esbmc::any_char();
    let b = esbmc::any_char();
    if a.cmp(&b) == Ordering::Less {
        assert!(a < b);
    }
    assert!(a.max(b) >= a && a.max(b) >= b);
    assert!(a.is_ascii_digit() == (a >= '0' && a <= '9'));
}
