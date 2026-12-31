#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

union View {
    padded: Padded,
    raw: u32,
}

const ONE: View = View { raw: 1 };

fn main() {
    assert!(unsafe { ONE.padded.a } == 1);
}
