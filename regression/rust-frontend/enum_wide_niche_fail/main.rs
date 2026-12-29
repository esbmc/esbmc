#[derive(Clone, Copy)]
#[repr(i128)]
enum Signed {
    A = 0,
    B = i128::MAX,
}

fn main() {
    let some = esbmc::any_bool();
    let opt = if some { Some(Signed::B) } else { None };
    // `None` is the tag -1 (u128::MAX); `Some(B)` keeps its own discriminant.
    match opt {
        Some(s) => assert!(s as i128 == i128::MAX - 1),
        None => assert!(!some),
    }
}
