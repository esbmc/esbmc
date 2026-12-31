#include <cstddef>
#include <new>
int nondet_int();

int main()
{
  std::size_t n = 28;
  char *p = (char *)::operator new(n);
  p[0] = 1;
  n = 2;
  if (nondet_int())
    p[1] = 2;
  int i = nondet_int();
  __ESBMC_assume(i > 0 && i < 28);
  p[i] = 7;
  __ESBMC_assert(p[0] == 1, "the object keeps the size it was made with");
  ::operator delete(p);
}
