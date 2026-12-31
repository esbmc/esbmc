struct Packet {
    kind: u8,
    body: [u8],
}

fn dangling() -> *const Packet {
    let bytes = [1u8, 2, 3];
    std::ptr::slice_from_raw_parts(bytes.as_ptr(), 2) as *const Packet
}

fn main() {
    let p = dangling();
    let p = unsafe { &*p };
    assert!(p.body.len() == 2);
}
