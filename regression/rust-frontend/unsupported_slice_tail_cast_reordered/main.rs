struct Packet {
    kind: u8,
    id: u32,
    body: [u8],
}

fn main() {
    let words = [1u32, 2, 3];
    let p = std::ptr::slice_from_raw_parts(words.as_ptr() as *const u8, 4);
    let p = p as *const Packet;
    let p = unsafe { &*p };
    assert!(p.kind == 1 || p.id == 1);
}
