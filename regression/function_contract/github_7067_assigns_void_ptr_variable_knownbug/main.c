/* A void * variable names no pointee type, so nothing is havocked and the
 * caller keeps x == 7 although wipe zeroes it (#7067). */
void wipe(void *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(1);

  *(int *)p = 0;
}

int main(void)
{
  int x = 7;
  void *v = &x;
  wipe(v);
  __ESBMC_assert(x == 7, "wipe zeroed x, so this must be reported");
  return 0;
}
