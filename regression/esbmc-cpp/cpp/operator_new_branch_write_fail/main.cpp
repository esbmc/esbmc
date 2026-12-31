#include <new>

int nondet_int();
unsigned nondet_uint();

int main()
{
  unsigned n = nondet_uint();
  if (n < 4 || n > 8)
    return 0;
  unsigned char *p = static_cast<unsigned char *>(::operator new(n));
  if (nondet_int())
    p[0] = 1;
  __ESBMC_assert(p[0] == 1, "p[0] is written on one path only");
  ::operator delete(p);
}
