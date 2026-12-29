// A pointer variable names no object, so everything it may point to is
// havocked: the callee writes b[1] as well as *q. Passing b directly is
// github_6961_assigns_ptr_param_fail.
#define N 4

void clr(int *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(p[0] == 0);

  for (int i = 0; i < N; i++)
    p[i] = 0;
}

int main(void)
{
  int b[N];
  int *q = b;
  b[1] = 7;
  clr(q);
  __ESBMC_assert(b[1] == 7, "b[1] survived the replaced call");
  return 0;
}
