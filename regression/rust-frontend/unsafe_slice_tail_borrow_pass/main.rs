struct Packet {
    kind: u8,
    body: [u8],
}

fn main() {
    let bytes = [1u8, 2, 3];
    let p = std::ptr::slice_from_raw_parts(bytes.as_ptr(), 2) as *const Packet;
    let body = unsafe { &(*p).body };
    assert!(body.len() == 2);
}
