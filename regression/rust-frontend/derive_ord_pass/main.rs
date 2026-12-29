use std::cmp::Ordering;

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
enum Level {
    Low,
    Mid(u8),
    High,
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = if x < 10 {
        Level::Low
    } else if x < 200 {
        Level::Mid(x)
    } else {
        Level::High
    };
    let b = Level::Mid(y);
    match a.cmp(&b) {
        Ordering::Less => assert!(x < 10 || (x < 200 && x < y)),
        Ordering::Equal => assert!(x == y && x >= 10 && x < 200),
        Ordering::Greater => assert!(x >= 200 || x > y),
    }
    assert!((a <= b) == (a.cmp(&b) != Ordering::Greater));
}
