/* The void * parameter names no pointee, but the argument is &x converted to
 * void *, so the havoc writes through &x (#7067). */
void wipe(void *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(1);

  *(int *)p = 0;
}

int main(void)
{
  int x = 7;
  wipe(&x);
  __ESBMC_assert(x == 7, "wipe zeroed x, so this must be reported");
  return 0;
}
