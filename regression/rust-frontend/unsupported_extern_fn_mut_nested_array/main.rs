extern "C" {
    fn fill(x: &mut [[u8; 64]; 65]);
}

fn main() {
    let mut x = [[0; 64]; 65];
    unsafe { fill(&mut x) };
}
