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
  __ESBMC_assert(q + i + 1 - q == 4 * i + 4, "a distance in bytes");
  return 0;
}
