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
    let mut v = View { bytes: [7; 4] };
    unsafe {
        (&raw mut v.padded).write(Padded { a: 1, b: 2 });
        let x = v.bytes;
        let _x = x;
    }
}
