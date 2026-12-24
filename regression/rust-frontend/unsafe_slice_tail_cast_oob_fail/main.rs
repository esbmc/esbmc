struct Packet {
    kind: u8,
    body: [u8],
}

fn main() {
    let bytes = [1u8, 2, 3];
    // The body holds two bytes, not three.
    let p = std::ptr::slice_from_raw_parts(bytes.as_ptr(), 3) as *const Packet;
    let p = unsafe { &*p };
    assert!(p.kind == 1 && p.body.len() == 3);
}
