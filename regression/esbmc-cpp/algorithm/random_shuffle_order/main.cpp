#include <algorithm>
#include <cassert>
#include <random>

int calls = 0;

int pick(int n)
{
  ++calls;
  return n - 1;
}

struct Pick
{
  int operator()(int n)
  {
    return pick(n);
  }
};

int main()
{
  int a[3] = {1, 2, 4};
  std::random_shuffle(a, a + 3);
  assert(a[0] + a[1] + a[2] == 7 && a[0] != a[1]);

  std::random_shuffle(a, a + 3, pick);
  assert(calls == 2);
  std::random_shuffle(a, a + 3, Pick());
  assert(calls == 4);

  std::mt19937 generator(1);
  std::shuffle(a, a + 3, generator);
  assert(a[0] + a[1] + a[2] == 7);
}
