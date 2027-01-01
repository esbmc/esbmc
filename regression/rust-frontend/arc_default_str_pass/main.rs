use std::sync::Arc;

#[derive(Default)]
struct Named {
    name: Arc<str>,
    id: u8,
}

fn main() {
    let x = esbmc::any_u8();
    let mut n = Named::default();
    assert!(n.name.is_empty() && n.id == 0 && Arc::strong_count(&n.name) == 2);
    let bytes: Arc<[u8]> = Arc::default();
    assert!(Arc::strong_count(&bytes) == 3);
    if x > 7 {
        n.name = Arc::from("ab");
    }
    assert!(n.name.len() == if x > 7 { 2 } else { 0 });
    assert!(Arc::strong_count(&bytes) == if x > 7 { 2 } else { 3 });
}
