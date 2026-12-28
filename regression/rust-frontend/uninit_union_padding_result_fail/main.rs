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

fn view() -> View {
    View { padded: Padded { a: 1, b: 2 } }
}

fn read(v: View) -> u8 {
    unsafe { v.bytes[1] }
}

fn main() {
    let x = read(view());
    let _x = x;
}
