/* #9060: as github_9060, with a failing assertion */
struct S
{
  int *p;
  int a[2];
};
int g = 0;

int f(void)
{
  struct S s;
  s.p = &g;
  return *s.p + 1;
}

int main(void)
{
  __ESBMC_assert(f() == 2, "fails");
  return 0;
}
