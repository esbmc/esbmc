use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    std::mem::forget(a);
}
