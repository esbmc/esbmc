use std::fmt::Debug;
fn main() {
    let x: &dyn Debug = if esbmc::any_bool() { &1u8 } else { &2u16 };
    println!("{:?}", x);
}
