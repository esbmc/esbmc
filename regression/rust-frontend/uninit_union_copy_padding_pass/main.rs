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

fn read(v: View) -> u8 {
    unsafe { v.bytes[1] }
}

// Every byte is data in `bytes`, so a copy keeps it.
fn main() {
    let mut v = View { padded: Padded { a: 1, b: 2 } };
    unsafe { v.bytes[1] = 5 };
    let copy = v;
    assert!(read(copy) == 5);
    assert!(read(*Box::new(copy)) == 5);
}
