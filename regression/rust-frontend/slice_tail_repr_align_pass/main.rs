#[repr(align(64))]
struct S<T: ?Sized> {
    head: u8,
    tail: T,
}

fn main() {
    let x = esbmc::any_u8();
    let s = S { head: x, tail: [1u32, 2, 3] };
    let r: &S<[u32]> = &s;
    let start = &s as *const S<[u32; 3]> as usize;
    let tail = &r.tail[0] as *const u32 as usize;
    assert!(start % 64 == 0);
    assert!(tail - start < 64 && tail % 4 == 0);
    assert!(std::mem::size_of_val(r) == 64);
    assert!(std::mem::align_of_val(r) == 64);
    assert!(r.head == x && r.tail[2] == 3);

    let b: Box<S<[u32]>> = Box::new(S { head: x, tail: [4u32, 5] });
    assert!(b.head == x && b.tail.len() == 2 && b.tail[1] == 5);
}
