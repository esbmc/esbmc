// Zero-sized objects take no storage, so two may share an address.
struct Empty;

static A: Empty = Empty;
static B: Empty = Empty;

fn main() {
    assert!(!std::ptr::eq(&A, &B));
}
