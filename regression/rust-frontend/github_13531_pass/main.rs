#[repr(C)]
union U {
    word: u32,
    byte: u8,
}

fn main() {
    let u = U { word: 0x0102_0304 };
    assert!(unsafe { u.byte } == 4);
    let mut v = U { byte: 1 };
    assert!(unsafe { v.byte } == 1);
    v.word = 7;
    assert!(unsafe { v.word } == 7);
}
