#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union View {
    padded: Padded,
    bytes: [u8; 4],
}

fn second(p: *const Padded) -> u8 {
    unsafe { *p.cast::<u8>().add(1) }
}

fn main() {
    let v = View { bytes: [7; 4] };
    let b = Box::new(unsafe { v.padded });
    assert!(b.a == 7);
    let x = second(&raw const *b);
    let _x = x;
}
