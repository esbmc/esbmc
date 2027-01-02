#[derive(Clone, Copy)]
union Word {
    a: u32,
    b: i32,
}
fn word(x: u32) -> Word {
    esbmc::ensures(|_: &Word| true);
    Word { a: x }
}
fn main() {
    word(esbmc::any_u32());
}
