// Both structs have the same member names, in a different order. The arrays are
// built by position and read by name.
struct forward
{
  int a, b, c;
};
struct backward
{
  int c, b, a;
};

unsigned nondet_uint();

int main()
{
  struct forward x[2] = {{1, 2, 3}, {1, 5, 3}};
  struct backward y[2] = {{3, 2, 1}, {3, 5, 1}};
  unsigned i = nondet_uint(), j = nondet_uint();
  __ESBMC_assume(i < 2 && j < 2);
  struct forward p = x[i];
  struct backward q = y[j];
  __ESBMC_assert(p.c == 3, "third member of forward");
  __ESBMC_assert(q.c == 3, "member of backward");
  return 0;
}
