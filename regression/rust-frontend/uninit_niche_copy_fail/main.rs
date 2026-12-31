use std::num::NonZeroU8;

fn main() {
    let mut v: Vec<Option<NonZeroU8>> = Vec::with_capacity(1);
    unsafe { v.set_len(1) };
    let e = v[0];
    let _e = e;
}
