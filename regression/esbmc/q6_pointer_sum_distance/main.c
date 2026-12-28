struct S
{
  int a;
  int b[8];
} s;
struct T
{
  int x, y;
};
int main()
{
  int *q = (int *)&s, *p = (int *)(struct T *)&s.b[1];
  unsigned i = __VERIFIER_nondet_uint() % 4;
  __ESBMC_assert(p + i - q == i + 2, "one sum");
  __ESBMC_assert(p + i + 1 - q == i + 3, "a nested sum");
  return 0;
}
