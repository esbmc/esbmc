mod std {
    pub mod string {
        pub struct String {
            pub vec: Vec<u8>,
        }
        impl String {
            pub fn retain(&mut self) {
                struct SetLenOnDrop<'a> {
                    s: &'a mut String,
                    idx: usize,
                    del_bytes: usize,
                }
                impl<'a> Drop for SetLenOnDrop<'a> {
                    fn drop(&mut self) {
                        assert!(self.idx + self.del_bytes + self.s.vec.len() == 1);
                    }
                }
                let _guard = SetLenOnDrop {
                    s: self,
                    idx: 0,
                    del_bytes: 0,
                };
            }
        }
    }
}

fn main() {
    let mut s = std::string::String { vec: Vec::new() };
    s.retain();
}
