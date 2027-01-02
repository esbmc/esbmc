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

fn main() {
    let v = View { padded: Padded { a: 1, b: 2 } };
    let x = unsafe { v.bytes[1] };
    let _x = x;
}
