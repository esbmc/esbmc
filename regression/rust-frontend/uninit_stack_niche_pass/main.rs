use std::mem::MaybeUninit;

fn main() {
    let c = esbmc::any_bool();
    let o = if c {
        Some(MaybeUninit::<char>::uninit())
    } else {
        None
    };
    let p = &o;
    assert!(p.is_some() == c);
}
