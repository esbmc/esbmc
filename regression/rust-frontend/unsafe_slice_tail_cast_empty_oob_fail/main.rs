struct Packet {
    kind: u8,
    body: [u8],
}

fn main() {
    let bytes = [1u8, 2, 3];
    // No byte is left for `kind`.
    let p = std::ptr::slice_from_raw_parts(bytes[3..].as_ptr(), 0) as *const Packet;
    let p = unsafe { &*p };
    assert!(p.body.len() == 0);
}
