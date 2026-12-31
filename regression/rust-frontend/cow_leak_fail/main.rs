use std::borrow::Cow;

#[inline(never)]
fn forget(own: bool) {
    let mut c = Cow::Borrowed("ab");
    if own {
        c.to_mut().push('c');
    }
    std::mem::forget(c);
}

fn main() {
    forget(esbmc::any_bool());
    forget(false);
}
