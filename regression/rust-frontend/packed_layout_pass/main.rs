// Fields of a packed struct follow each other without padding, also in arrays,
// other structs and enums.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
    c: u16,
}
struct Outer {
    x: u32,
    p: P,
}
enum E {
    None,
    Some(P),
}
fn main() {
    let x = esbmc::any_u8();
    let mut a = [P {
        a: x,
        b: 0x0102_0304,
        c: 5,
    }; 2];
    assert!(size_of::<P>() == 7 && align_of::<P>() == 1);
    let start = (&raw const a) as usize;
    assert!((&raw const a[0].b) as usize - start == 1);
    assert!((&raw const a[1].c) as usize - start == 12);
    a[1].b = u32::from(x) + 1;
    a[1].c += 1;
    assert!(a[1].b == u32::from(x) + 1 && a[1].c == 6 && a[0].b == 0x0102_0304);
    let bytes = (&raw const a).cast::<u8>();
    assert!(unsafe { *bytes.add(1) } == 4 && unsafe { *bytes.add(7) } == x);
    let o = Outer { x: 9, p: a[1] };
    assert!(size_of::<Outer>() == 12 && o.x == 9 && o.p.b == a[1].b);
    let e = if x > 7 { E::Some(o.p) } else { E::None };
    match &e {
        E::Some(p) => assert!(p.a == x && p.c == 6 && x > 7),
        E::None => assert!(x <= 7),
    }
}
