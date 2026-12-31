use std::borrow::Cow;

fn check(own: bool, len: usize) {
    let mut c = Cow::Borrowed("ab");
    if own {
        c.to_mut().push('c');
    }
    let d = c.clone();
    c = Cow::Borrowed("d");
    assert!(c.len() == 1 && d.len() == len);
}

// One call per case keeps the lengths constant, which Z3 needs to finish in time.
fn main() {
    if esbmc::any_bool() {
        check(true, 3);
    } else {
        check(false, 2);
    }
}
