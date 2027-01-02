// The assignment of `o.i` leaves the byte after `o.i.1` without a value.
#[repr(C)]
struct I(u16, u8);
#[repr(C)]
struct O {
    b: u8,
    c: u8,
    i: I,
}

fn main() {
    let mut o = O {
        b: 1,
        c: 2,
        i: I(3, 4),
    };
    unsafe { *(&raw mut o.b).add(5) = 7 };
    o.i = I(5, 6);
    let x = unsafe { *(&raw const o.b).add(5) };
    assert!(x == x);
    let _ = (o.b, o.c, o.i.0, o.i.1);
}
