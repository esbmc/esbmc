#[repr(align(64))]
struct S<T: ?Sized> {
    head: u8,
    tail: T,
}

fn main() {
    let x = esbmc::any_u8();
    let s = S { head: x, tail: [1u32, 2, 3] };
    let r: &S<[u32]> = &s;
    assert!(r.head == x && r.tail[2] == 3);
    assert!(std::mem::size_of_val(r) != 64);
}
