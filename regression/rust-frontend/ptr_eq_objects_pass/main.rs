// Two live objects have different addresses, whatever they hold.
use std::ptr;

static A: u32 = 1;
static B: u32 = 1;
static mut M: [u8; 2] = [1, 1];

struct P {
    a: u8,
    b: u32,
}

fn same(x: &u32, y: &u32) -> bool {
    ptr::eq(x, y)
}

fn main() {
    let x = esbmc::any_u32();
    let y = x;
    assert!(!same(&x, &y));
    assert!(same(&x, &x));
    assert!(!ptr::eq(&A, &B) && ptr::eq(&A, &A));
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let a = [x; 3];
    let p = P { a: 1, b: x };
    assert!(&raw const a[i] != &raw const y);
    assert!(&raw const p.b != &raw const a[i]);
    assert!(&raw const p.a != (&raw const a[2]).cast());
    assert!(&raw const M != (&raw const A).cast());
}
