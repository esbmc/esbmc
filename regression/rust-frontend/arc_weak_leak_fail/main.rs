use std::sync::Arc;

#[inline(never)]
fn watch(x: u8) {
    let a = Arc::new(x);
    std::mem::forget(Arc::downgrade(&a));
}

// The value is dropped, but the counts stay allocated for the forgotten `Weak`.
// The second call overwrites the pointer that the first left on the stack, where
// LeakSanitizer would find it.
fn main() {
    let x = esbmc::any_u8();
    watch(x);
    watch(x);
}
