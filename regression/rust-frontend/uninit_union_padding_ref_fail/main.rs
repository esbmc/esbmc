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

fn reset(p: &mut Padded) {
    *p = Padded { a: 1, b: 2 };
}

fn main() {
    let mut v = View { bytes: [7; 4] };
    unsafe {
        reset(&mut v.padded);
        let x = v.bytes[1];
        let _x = x;
    }
}
