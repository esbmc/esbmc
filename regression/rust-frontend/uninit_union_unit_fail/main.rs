#[repr(C)]
union U {
    nothing: (),
    word: u32,
}

fn main() {
    let u = U { nothing: () };
    let x = unsafe { u.word };
    let _x = x;
}
