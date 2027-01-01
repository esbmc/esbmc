#include <cstddef>
#include <new>
int nondet_int();

int main()
{
  std::size_t n = 28;
  char *p = (char *)::operator new(n);
  p[27] = 1;
  if (nondet_int())
  {
    n = nondet_int();
    p[27] = 2;
  }
  p[5] = 3;
  __ESBMC_assert(p[27] == 1 || p[27] == 2, "one of the two writes");
  ::operator delete(p);
}
