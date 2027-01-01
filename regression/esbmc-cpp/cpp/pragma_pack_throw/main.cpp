#include <cassert>
#include <cstdint>

#pragma pack(push, 2)
struct S
{
  int i;
  char c[18];
  int j;
};
#pragma pack(pop)
struct __attribute__((packed)) P
{
  int i;
  char c[18];
  int j;
};

template <class T>
void check()
{
  try
  {
    throw T();
  }
  catch (T &e)
  {
    // __cxa_allocate_exception aligns like malloc
    assert((uintptr_t)&e % 16 == 0);
    int *p = &e.i;
    *p = 2;
    assert(e.i == 2);
  }
}

int main()
{
  check<S>();
  check<P>();
}
