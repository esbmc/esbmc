#include <cassert>
template <typename P> void call(P p) { p(0); }
int main() {
  int x = 0; double d = 0; char c = 0;
  call([&](int) { x = 1; });
  call([&](int) { d = 2.5; c = 7; });
  assert(x == 1 && d == 2.5 && c == 8);
}
