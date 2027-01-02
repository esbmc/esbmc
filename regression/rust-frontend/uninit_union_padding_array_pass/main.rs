#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[repr(C)]
union Rows {
    rows: [Padded; 2],
    bytes: [u8; 8],
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 8);
    let r = Rows { rows: [Padded { a: 1, b: 2 }; 2] };
    // The padding is at 1 and 5.
    esbmc::assume(i % 4 != 1);
    let x = unsafe { r.bytes[i] };
    assert!(x <= 2);
}
