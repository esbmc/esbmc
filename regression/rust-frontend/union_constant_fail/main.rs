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

const ONE: View = View { raw: 0x0203_0401 };

fn main() {
    let i = esbmc::any_u8();
    assert!(unsafe { ONE.padded.a } != i);
}
