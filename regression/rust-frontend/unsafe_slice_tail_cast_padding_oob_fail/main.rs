struct Packet {
    id: u16,
    kind: u8,
    body: [u8],
}

fn main() {
    let words = [1u16, 2, 3];
    let bytes = words.as_ptr() as *const u8;
    let p = std::ptr::slice_from_raw_parts(bytes, 3) as *const Packet;
    assert!(unsafe { &*p }.body.len() == 3);
    // Its five bytes from the second word do not fit: with the padding, 6.
    let p = unsafe { std::ptr::slice_from_raw_parts(bytes.add(2), 2) } as *const Packet;
    let p = unsafe { &*p };
    assert!(p.id == 2);
}
