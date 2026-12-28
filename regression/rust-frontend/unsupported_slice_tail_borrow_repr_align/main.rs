#[repr(align(16))]
struct S<T: ?Sized> {
    head: u8,
    tail: T,
}

fn main() {
    let s = S { head: 1, tail: [2u8, 3] };
    let p: *const S<[u8]> = &s;
    let r = unsafe { &*p };
    assert!(r.head == 1 && r.tail[1] == 3);
}
