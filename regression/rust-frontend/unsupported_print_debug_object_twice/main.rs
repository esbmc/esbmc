use std::fmt::Debug;

fn main() {
    let n = esbmc::any_u8();
    println!("{0:?} {0:p}", &n as &dyn Debug);
}
