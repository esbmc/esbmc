struct S<T: ?Sized> {
    head: u8,
    tail: T,
}
const C: &S<[u8]> = &S { head: 4, tail: [5, 6] };

fn main() {
    assert!(C.head == 4 && C.tail[1] == 6);
}
