use std::sync::{LazyLock, OnceLock};

static BASE: LazyLock<u8> = LazyLock::new(|| 5);
static NEXT: LazyLock<u8> = LazyLock::new(|| *BASE + 1);
static LAST: OnceLock<u8> = OnceLock::new();

fn main() {
    if esbmc::any_bool() {
        assert!(*BASE == 5);
    }
    assert!(*LAST.get_or_init(|| *NEXT * 2) == 10);
    assert!(*NEXT == 6);
}
