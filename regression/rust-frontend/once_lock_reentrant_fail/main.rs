use std::sync::OnceLock;

static CELL: OnceLock<u8> = OnceLock::new();

fn main() {
    CELL.get_or_init(|| *CELL.get_or_init(|| 1) + 1);
}
