#[repr(C)]
struct T<U: ?Sized> {
    n: u32,
    tail: U,
}

fn main() {
    let t = T {
        n: 1,
        tail: [2u8, 3],
    };
    let t: &T<[u8]> = &t;
    let p = t.tail.as_ptr();
    let x = unsafe { *p.add(1) };
    assert!(x == 3);
    let _ = t.n;
}
