use std::borrow::Cow;

fn main() {
    let mut c = Cow::Borrowed("ab");
    if esbmc::any_bool() {
        c.to_mut().push('c');
    }
    std::mem::forget(c);
}
