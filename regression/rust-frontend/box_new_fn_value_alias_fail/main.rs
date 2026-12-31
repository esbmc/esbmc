// Each call allocates its own object.
fn main() {
    let f: fn(u8) -> Box<u8> = Box::new;
    let mut first = f(1);
    let second = f(1);
    *first = 2;
    assert!(*first == *second);
}
