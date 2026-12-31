struct S {
    a: u8,
    b: u32,
}
static X: S = S { a: 1, b: 2 };

fn main() {
    assert!(X.a == 1);
    let p = &raw const X.b as *mut u32;
    unsafe { *p = 3 };
}
