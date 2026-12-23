// A reference to a struct ending in a slice is wider in ESBMC than in Rust, so
// `Holder` keeps its natural layout.
struct Tail<T: ?Sized> {
    a: u8,
    b: u16,
    t: T,
}
struct Holder<'a> {
    n: u8,
    tail: &'a Tail<[u8]>,
}
fn main() {
    let x = esbmc::any_u8();
    let t = Tail { a: 1, b: 2, t: [x, 4] };
    let h = Holder { n: 7, tail: &t };
    assert!(h.n == 7 && h.tail.a == 1 && h.tail.b == 2);
    assert!(h.tail.t[0] == x && h.tail.t.len() == 2);
}
