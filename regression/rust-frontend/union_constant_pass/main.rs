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
    let p = unsafe { ONE.padded };
    assert!(p.a == 1 && p.b == 0x0203);
    assert!(unsafe { ONE.raw } >> (i % 4 * 8) != 0);
}
