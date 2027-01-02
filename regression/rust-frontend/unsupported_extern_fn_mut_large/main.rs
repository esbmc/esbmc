extern "C" {
    fn fill(x: &mut [u8; 4097]);
}

fn main() {
    let mut x = [0; 4097];
    unsafe { fill(&mut x) };
}
