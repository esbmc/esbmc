#[repr(C)]
struct Packet {
    tag: u16,
    body: [Pair; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair {
    low: u8,
    high: u16,
}

fn main() {
    let x = esbmc::any_u16();
    let packet = Packet {
        tag: 9,
        body: [Pair { low: 1, high: 2 }, Pair { low: 3, high: x }],
    };
    let mut out = [Pair { low: 0, high: 0 }; 2];
    unsafe { std::ptr::copy_nonoverlapping(packet.body.as_ptr(), out.as_mut_ptr(), 2) };
    assert!(packet.tag == 9 && out[0].low == 1 && out[0].high == 2);
    assert!(out[1].low == 3 && out[1].high == x);
}
