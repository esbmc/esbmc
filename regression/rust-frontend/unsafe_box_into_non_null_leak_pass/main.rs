#![feature(box_vec_non_null)]

fn main() {
    let p = Box::into_non_null(Box::new(esbmc::any_u32()));
    drop(unsafe { Box::from_non_null(p) });
}
