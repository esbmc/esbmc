use std::mem::{align_of_val, size_of_val};

trait T {}
struct A(#[allow(dead_code)] u8);
struct B(#[allow(dead_code)] u64, #[allow(dead_code)] u8);
impl T for A {}
impl T for B {}
struct Tail<V: ?Sized> {
    #[allow(dead_code)]
    head: u16,
    tail: V,
}

fn main() {
    let (a, b) = (Tail { head: 1, tail: A(2) }, Tail { head: 1, tail: B(2, 3) });
    let large = esbmc::any_bool();
    let t: &Tail<dyn T> = if large { &b } else { &a };
    let (size, align) = (size_of_val(t), align_of_val(t));
    assert!(size == if large { 24 } else { 4 });
    assert!(align == if large { 8 } else { 2 });
    assert!(align_of_val(&t.tail) == if large { 8 } else { 1 });
    assert!(size_of_val(&t.tail) == if large { 16 } else { 1 });
}
