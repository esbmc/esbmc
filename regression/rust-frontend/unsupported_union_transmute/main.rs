#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[derive(Clone, Copy)]
union Hollow {
    padded: Padded,
    first: u8,
}

fn main() {
    let h = Hollow { first: 1 };
    let _x: u32 = unsafe { std::mem::transmute(h) };
}
