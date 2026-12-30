use std::sync::OnceLock;

#[inline(never)]
fn forget(set: bool) {
    let cell = OnceLock::new();
    if set {
        cell.get_or_init(|| Box::new(1u8));
    }
    std::mem::forget(cell);
}

fn main() {
    forget(esbmc::any_bool());
    forget(false);
}
