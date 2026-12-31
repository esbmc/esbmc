#[repr(C)]
union U {
    word: u32,
    byte: u8,
}

fn main() {
    let u = U { byte: 1 };
    let x = unsafe { u.word };
    assert!(x == x);
}
