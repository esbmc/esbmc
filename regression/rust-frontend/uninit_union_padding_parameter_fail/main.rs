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

fn second(p: Padded) -> u8 {
    unsafe { *(&raw const p).cast::<u8>().add(1) }
}

fn main() {
    let v = View { bytes: [7; 4] };
    let x = second(unsafe { v.padded });
    let _x = x;
}
