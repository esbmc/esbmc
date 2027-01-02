#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Parts {
    low: u8,
    high: u16,
}

union Bits {
    parts: Parts,
    bytes: [u8; 3],
}

fn main() {
    let b = Bits { bytes: [esbmc::any_u8(); 3] };
    let _ = &b;
}
