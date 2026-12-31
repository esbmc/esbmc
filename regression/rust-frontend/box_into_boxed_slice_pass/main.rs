#![feature(box_into_boxed_slice)]

fn main() {
    let x = esbmc::any_u32();
    let s: Box<[u32]> = Box::into_boxed_slice(Box::new(x));
    assert!(s.len() == 1 && s[0] == x);
}
