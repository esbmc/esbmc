#include <new>

int main()
{
  int *p = static_cast<int *>(operator new(sizeof(int)));
  __ESBMC_assert(*p == 0, "operator new does not initialise the storage");
  operator delete(p);
}
