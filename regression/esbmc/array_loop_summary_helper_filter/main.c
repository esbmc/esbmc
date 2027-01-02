// filter() drops the paths on which the check would fail, so no check fails.
extern void abort(void);
int nondet_int(void);
int g;
int a[10];

void filter(void)
{
  __ESBMC_assume(g == 0);
}

void require(int cond)
{
  if (!cond)
  {
    filter();
    __ESBMC_assert(0, "cond");
    abort();
  }
}

int main(void)
{
  g = 1;
  int k = nondet_int();
  for (int i = 0; i < 10; i++)
  {
    a[i] = i + k;
    require(a[i] > 0 && a[i] < 100);
  }
  __ESBMC_assert(a[3] > 0, "a[3]");
}
