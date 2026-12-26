#[repr(C)]
#[derive(Clone, Copy)]
union U {
    word: u32,
    bytes: [u8; 4],
    half: u16,
}

fn main() {
    let u = U { half: 1 };
    assert!(unsafe { u.bytes[1] } == 0);
    let x = unsafe { u.bytes[2] };
    let _x = x;
}
