use std::mem::transmute;

#[derive(Clone, Copy)]
union Short {
    low: u8,
    whole: u16,
}

fn main() {
    let u = Short { low: esbmc::any_u8() };
    let _w: u16 = unsafe { transmute(u) };
}
