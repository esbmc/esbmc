/* #9060: a returning function leaves no value-set entries for its locals */
struct S
{
  int *p;
  int a[2];
};
int g;

int f(void)
{
  struct S s;
  s.p = &g;
  return *s.p;
}

int main(void)
{
  f();
  __ESBMC_assert(1, "holds");
  return 0;
}
