#include <cassert>
template <typename P> void call(P p) { p(0); }
int main() {
  int x = 0, y = 0, z = 0;
  call([&](int) { x = 1; });
  call([&](int) { y = 2; z = 3; });
  assert(x == 1 && y == 2 && z == 3);
}
