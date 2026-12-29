use std::fmt::Debug;
fn main() {
    let x: &dyn Debug = &1u8;
    println!("{:?}", x);
}
