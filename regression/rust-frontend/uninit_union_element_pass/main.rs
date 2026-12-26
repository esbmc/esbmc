#[repr(C)]
#[derive(Clone, Copy)]
union U {
    word: u32,
    bytes: [u8; 4],
    half: u16,
}

fn main() {
    let mut u = U { half: 1 };
    assert!(unsafe { u.bytes[1] } == 0);
    unsafe {
        u.bytes[2] = 0;
        u.bytes[3] = 0;
    }
    assert!(unsafe { u.word } == 1);
}
