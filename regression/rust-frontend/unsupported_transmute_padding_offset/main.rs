#[repr(C)]
struct From {
    a: u8,
    b: u16,
}

#[repr(C)]
struct To {
    a: u16,
    b: u8,
}

fn main() {
    let to = unsafe { core::mem::transmute::<From, To>(From { a: 1, b: 2 }) };
    assert!(to.b == 2);
}
