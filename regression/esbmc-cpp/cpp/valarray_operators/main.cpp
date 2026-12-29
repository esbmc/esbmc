#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(6, 2), b(4, 2);
  assert((a / b)[1] == 1 && (a - 1)[0] == 5 && (10 - a)[1] == 4);
  assert((a & b)[0] == 4 && (a | 1)[0] == 7 && (a ^ b)[1] == 2);
  assert((a << 1)[0] == 12 && (a >> 1)[1] == 3 && (a % b)[0] == 2);
  assert((a > b)[0] && !(a <= b)[1] && (a != 5)[0] && (a && b)[1]);

  a <<= b;
  assert(a[1] == 96);
  a &= 32;
  assert(a[0] == 32);
}
