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

fn padded(v: View) -> Padded {
    unsafe { v.padded }
}

fn main() {
    let p = padded(View { bytes: [7; 4] });
    assert!(p.b == 0x0707);
    let x = second(&raw const p);
    let _x = x;
}
