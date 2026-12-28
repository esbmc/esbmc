struct Packet {
    align: [u32; 0],
    body: [u8],
}

fn main() {
    let words = [1u32, 2];
    // No byte of `align` is read, so its alignment would not be checked.
    let p = std::ptr::slice_from_raw_parts(words.as_ptr() as *const u8, 2);
    let p = p as *const Packet;
    let p = unsafe { &*p };
    assert!(p.body.len() == 2 && p.align.len() == 0);
}
