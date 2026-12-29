_Bool nondet_bool(void);
unsigned nondet_uint(void);
struct W { int e[4096]; };
int main(void)
{
  struct W a, b;
  unsigned i = nondet_uint(), j = nondet_uint();
  __ESBMC_assume(i < 4096 && j < 4096);
  a.e[i] = 1;
  b.e[j] = 2;
  _Bool c = nondet_bool();
  struct W w = c ? a : b;
  __ESBMC_assert(!c || w.e[i] == 1, "w is a");
  return 0;
}
