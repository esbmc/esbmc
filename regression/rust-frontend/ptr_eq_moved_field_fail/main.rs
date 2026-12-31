// Struct update moves `a.y` out of `a`, whose storage rustc may then reuse.
struct Big([u64; 2]);
struct S {
    x: u8,
    y: Big,
}

fn main() {
    let a = S {
        x: 1,
        y: Big([2; 2]),
    };
    let p = &raw const a.y;
    let b = S { x: 3, ..a };
    assert!(&raw const b.y != p);
    assert!(b.x == 3 && b.y.0[1] == 2);
}
