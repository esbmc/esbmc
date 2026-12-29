fn a() {}

fn main() {
    let f: fn() = a;
    let g: fn() = a;
    assert!(f == g);
}
