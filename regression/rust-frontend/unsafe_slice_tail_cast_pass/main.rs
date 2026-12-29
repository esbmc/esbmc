struct Packet {
    kind: u8,
    flags: u8,
    body: [u8],
}

impl Packet {
    fn new(bytes: &mut [u8]) -> &mut Self {
        assert!(bytes.len() >= 2);
        let body = bytes.len() - 2;
        let p = std::ptr::slice_from_raw_parts_mut(bytes.as_mut_ptr(), body);
        unsafe { &mut *(p as *mut Self) }
    }
}

fn main() {
    let v = esbmc::any_u8();
    let mut bytes = [1, 2, 3, v];
    let p = Packet::new(&mut bytes);
    assert!(p.kind == 1 && p.flags == 2 && p.body.len() == 2 && p.body[1] == v);
    p.flags = 7;
    p.body[0] = v;
    assert!(bytes[0] == 1 && bytes[1] == 7 && bytes[3] == v);
    assert!(bytes[2] == v);
}
