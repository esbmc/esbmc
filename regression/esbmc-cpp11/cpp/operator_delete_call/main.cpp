#include <cassert>
#include <new>

struct S
{
  int v;
  S() : v(4)
  {
  }
};

int main()
{
  void *storage = ::operator new(sizeof(S));
  S *s = new (storage) S;
  assert(s->v == 4);
  s->~S();
  ::operator delete(storage);

  unsigned n;
  if (n == 0 || n > 3)
    return 0;
  int *a = static_cast<int *>(operator new[](n * sizeof(int)));
  a[n - 1] = 1;
  operator delete[](a);
}
