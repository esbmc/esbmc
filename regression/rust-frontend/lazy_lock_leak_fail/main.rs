use std::sync::LazyLock;

#[inline(never)]
fn forget(run: bool) {
    let lazy = LazyLock::new(|| Box::new(1u8));
    if run {
        assert!(**lazy == 1);
    }
    std::mem::forget(lazy);
}

fn main() {
    forget(esbmc::any_bool());
    forget(false);
}
