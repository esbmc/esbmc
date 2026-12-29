// The `()` takes a byte in ESBMC, so an element is larger than in rustc.
struct Padded {
    _a: u8,
    _u: (),
    b: u64,
    _c: u16,
}

fn padded(b: u64) -> Padded {
    Padded {
        _a: 1,
        _u: (),
        b,
        _c: 3,
    }
}

fn main() {
    let values = [padded(1), padded(2), padded(3)];
    let mut s = &values[..2];
    let shift = esbmc::any_bool() as usize;
    unsafe { *(&raw mut s as *mut *const Padded) = values.as_ptr().wrapping_add(shift) };
    let t = s;
    assert!(t[1].b == 2 + shift as u64);
}
