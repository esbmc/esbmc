use std::ptr::NonNull;

#[repr(C)]
struct Pair {
    a: u32,
    b: u32,
}

fn main() {
    let mut x = esbmc::any_u32();
    let before = x;
    let p = &raw mut x;
    let r: &u32 = unsafe { &*p };
    assert!(*r == before);
    let m: &mut u32 = unsafe { &mut *p };
    *m = 5;
    assert!(x == 5);

    let mut pair = Pair { a: 11, b: 12 };
    let a = pair.a;
    let q = &raw mut pair;
    let field: &u32 = unsafe { &(*q).a };
    assert!(*field == a);
    unsafe { *(&mut (*q).b) = 9 };
    assert!(pair.b == 9);

    let mut arr = [1u16, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let e: &mut u16 = unsafe { &mut *arr.as_mut_ptr().add(i) };
    *e = 7;
    assert!(arr[i] == 7);

    let mut y = 40u64;
    let v = y;
    let mut n = NonNull::from(&mut y);
    assert!(unsafe { *n.as_ref() } == v);
    unsafe { *n.as_mut() = 3 };
    assert!(y == 3);
}
