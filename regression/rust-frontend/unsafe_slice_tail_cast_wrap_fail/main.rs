struct Packet {
    kind: u8,
    body: [u8],
}

fn record(bytes: &[u8], at: usize, len: usize) -> &Packet {
    // With len == 0 the body's length wraps, and its end is before `at`.
    let body = len.wrapping_sub(2);
    let p = std::ptr::slice_from_raw_parts(bytes[at..].as_ptr(), body) as *const Packet;
    unsafe { &*p }
}

fn main() {
    let bytes = [1u8, 2, 3, 4];
    assert!(record(&bytes, 3, 0).kind == 4);
}
