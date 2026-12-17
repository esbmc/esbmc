fn fail() -> ! {
    panic!("unreachable state")
}

fn main() {
    if esbmc::any_u8() == 3 {
        fail();
    }
}
