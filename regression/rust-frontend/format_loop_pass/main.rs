fn tag(n: u32) -> String {
    format!("tag-{n}")
}

fn main() {
    for n in 9..12 {
        let s = tag(n);
        assert!(s.len() == if n < 10 { 5 } else { 6 });
    }
}
