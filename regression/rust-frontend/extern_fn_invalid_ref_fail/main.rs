extern "C" {
    fn f(x: &bool) -> u32;
}

fn main() {
    let x = 2u8;
    unsafe {
        let r = &*(&raw const x as *const bool);
        f(r);
    }
}
