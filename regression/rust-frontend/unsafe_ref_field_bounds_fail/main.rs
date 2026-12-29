#[repr(C)]
struct Pair {
    a: u32,
    b: u32,
}

fn main() {
    let x = Pair { a: esbmc::any_u32(), b: esbmc::any_u32() };
    let p = &raw const x.b as *const Pair;
    let _r: &u32 = unsafe { &(*p).b };
}
