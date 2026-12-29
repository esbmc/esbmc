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
    let t = Tail { a: 1, b: 2, t: [3, 4] };
    let h = Holder { n: 7, tail: &t };
    assert!(h.n == 7 && h.tail.a == 1 && h.tail.b == 2);
    assert!(h.tail.t[1] == 5);
}
