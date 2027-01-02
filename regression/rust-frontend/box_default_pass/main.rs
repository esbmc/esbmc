// `Box::default` allocates with `new_uninit` and writes `T::default()`.
#[derive(Default)]
struct Pair {
    a: u8,
    b: u32,
}
fn main() {
    let n: Box<u32> = Box::default();
    assert!(*n == 0);
    let p: Box<Pair> = Box::default();
    assert!(p.a == 0 && p.b == 0);
    let t: Box<bool> = Box::default();
    assert!(!*t);
}
