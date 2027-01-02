#include <cassert>
struct C { template <typename P> void call(P p) { p(0); } };
int main() {
  C c; int x = 0, y = 0, z = 0;
  c.call([&](int) { x = 1; });
  c.call([&](int) { y = 2; z = 3; });
  assert(x == 1 && y == 2 && z == 3);
}
