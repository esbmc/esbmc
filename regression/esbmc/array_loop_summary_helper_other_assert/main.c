// The assertion in require() is not about its argument, so the summary must
// not check the argument at one index only.
extern void abort(void);
int nondet_int(void);
int g;
int a[10];

void require(int cond)
{
  if (!cond)
  {
    __ESBMC_assert(g == 0, "g");
    abort();
  }
}

int main(void)
{
  for (int i = 0; i < 10; i++)
    a[i] = nondet_int();
  for (int i = 0; i < 10; i++)
    require(a[i] > 0);
  __ESBMC_assert(a[3] > 0, "a[3]");
}
