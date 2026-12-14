#[derive(PartialEq)]
struct Pair {
    a: i8,
    b: bool,
}

fn main() {
    let p = Pair { a: 5, b: true };
    let q = Pair { a: 5, b: esbmc::any_bool() };
    assert!(p == q);
}
