use std::fmt::Debug;

fn main() {
    let n = 1u8;
    let object: &dyn Debug = &n;
    dbg!(object);
}
