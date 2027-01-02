struct S<T: ?Sized> {
    a: u8,
    b: u32,
    t: T,
}

fn main() {
    let s = S { a: 1, b: 2, t: [3u8, 4] };
    let p: *const S<[u8]> = &s;
    // rustc places `b` first.
    let p = p as *const u8;
    assert!(unsafe { *p } == 1 && s.b == 2);
}
