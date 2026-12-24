struct Packet {
    id: u16,
    body: [u8],
}

fn main() {
    let words = [1u16, 2, 3];
    let bytes = unsafe { (words.as_ptr() as *const u8).add(1) };
    let p = std::ptr::slice_from_raw_parts(bytes, 2) as *const Packet;
    let p = unsafe { &*p };
    assert!(p.body.len() == 2);
}
