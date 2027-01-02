struct Packet {
    kind: u8,
    body: [u16],
}

fn main() {
    let words = [1u16, 2, 3];
    // No sized field has the struct's alignment.
    let p = std::ptr::slice_from_raw_parts(words.as_ptr(), 1);
    let p = p as *const Packet;
    let p = unsafe { &*p };
    assert!(p.kind == 1);
}
