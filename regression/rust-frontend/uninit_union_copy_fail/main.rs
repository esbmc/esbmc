#[repr(C)]
#[derive(Clone, Copy)]
union U {
    word: u32,
    half: u16,
}

fn make() -> U {
    U { half: 1 }
}

fn main() {
    let u = make();
    let v = u;
    let x = unsafe { v.word };
    assert!(x == x);
}
