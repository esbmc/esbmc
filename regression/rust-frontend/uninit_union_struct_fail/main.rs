#[repr(C)]
#[derive(Clone, Copy)]
union U {
    word: u32,
    byte: u8,
}

struct S {
    id: u8,
    u: U,
}

fn main() {
    let s = S { id: 1, u: U { byte: 2 } };
    assert!(s.id == 1);
    let x = unsafe { s.u.word };
    let _x = x;
}
